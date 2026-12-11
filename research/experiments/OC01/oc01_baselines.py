"""OC01 Round 34: ordinary predictive baselines for G0/G1 (no compatibility mechanism).

Modes
  train   --run NAME --seed S [--init CKPT] [--steps N] [--data A|B|AB] [--blind] [--freeze-enc] [--replay]
          [--max-seconds T] [--out DIR]       resumable; exit code 3 if stopped by --max-seconds
  eval    --ckpt CKPT --out JSON              per-episode sums on A_val, B_val, C_test (+ probes, + branches)
  report  --dir DIR                           G0/G1 summary from eval JSONs
Privileged simulator state is used only for evaluation labels and evaluation-only probes (detached latents).
"""
import argparse, json, os, sys, time, glob, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

CTX, HOR, ZD = 3, 3, 128
POS0 = np.array([0, 0.7, 0.2], np.float32)


def scale_proprio(p):  # fixed a-priori constants (no dataset statistics): pos, vel, grip
    p = p.copy(); p[..., :3] = (p[..., :3] - POS0) / 0.3; p[..., 3:6] = p[..., 3:6] * 10.0
    return p


class Split:
    """Concatenated npz files of one split; windows of CTX+HOR frames."""
    def __init__(self, files, dev):
        img, pr, ac, pv, win, ep = [], [], [], [], [], []; io = jo = e = 0
        for f in files:
            d = np.load(f); L = d["lengths"]; i = j = 0
            img.append(d["img"]); pr.append(d["proprio"]); ac.append(d["action"]); pv.append(d["priv"])
            for l in L:
                for t in range(0, l - (CTX + HOR) + 2):
                    win.append((io + i + t, jo + j + t)); ep.append(e)
                i += l + 1; j += l; e += 1
            io += len(d["img"]); jo += len(d["action"])
        self.img = torch.from_numpy(np.concatenate(img)).to(dev)
        self.pr = torch.from_numpy(scale_proprio(np.concatenate(pr).astype(np.float32))).to(dev)
        self.ac = torch.from_numpy(np.concatenate(ac)).to(dev)
        self.priv = np.concatenate(pv); self.win = np.array(win); self.ep = np.array(ep); self.n_ep = e; self.dev = dev

    def batch(self, idx):
        b = self.win[idx]; fi = torch.from_numpy(b[:, :1] + np.arange(CTX + HOR)).to(self.dev); ai = torch.from_numpy(b[:, 1:2] + np.arange(CTX + HOR - 1)).to(self.dev)
        return self.img[fi].permute(0, 1, 4, 2, 3).float() / 255., self.pr[fi], self.ac[ai], b


class Net(nn.Module):
    def __init__(s, blind=False):
        super().__init__(); s.blind = blind
        c = lambda i, o: nn.Sequential(nn.Conv2d(i, o, 4, 2, 1), nn.GroupNorm(8, o), nn.SiLU())
        s.enc = nn.Sequential(c(6, 32), c(32, 64), c(64, 128), c(128, 256), nn.Flatten(), nn.Linear(4096, ZD))
        s.dec_fc = nn.Linear(ZD, 4096)
        d = lambda i, o: nn.Sequential(nn.ConvTranspose2d(i, o, 4, 2, 1), nn.GroupNorm(8, o), nn.SiLU())
        s.dec = nn.Sequential(d(256, 128), d(128, 64), d(64, 32), nn.ConvTranspose2d(32, 6, 4, 2, 1))
        s.dyn = nn.Sequential(nn.Linear(CTX * (ZD + 4 + 7), 512), nn.SiLU(), nn.Linear(512, 512), nn.SiLU(), nn.Linear(512, ZD))
        s.phead = nn.Linear(ZD, 7)

    def decode(s, z): return torch.sigmoid(s.dec(s.dec_fc(z).view(-1, 256, 4, 4)))

    def rollout(s, x, pr, a):
        """x (B,6,6,64,64) frames, pr (B,6,7), a (B,5,4). Returns predicted latents (B,HOR,ZD), predicted proprio (B,HOR,7), context latents.
        Open-loop: after the context, only predicted latents and predicted proprio are fed back (no future observation)."""
        B = x.shape[0]; z = s.enc(x[:, :CTX].flatten(0, 1)).view(B, CTX, -1)
        if s.blind: a = torch.zeros_like(a)
        cz = [z[:, k] for k in range(CTX)]; ca = [a[:, k] for k in range(CTX)]; cp = [pr[:, k] for k in range(CTX)]; zs, ps = [], []
        for h in range(HOR):
            zn = cz[-1] + s.dyn(torch.cat([torch.cat([cz[k], ca[k], cp[k]], -1) for k in range(CTX)], -1)); pn = s.phead(zn)
            zs.append(zn); ps.append(pn); cz = cz[1:] + [zn]; cp = cp[1:] + [pn]
            ca = ca[1:] + [a[:, CTX + h] if CTX + h < a.shape[1] else a[:, -1]]
        return torch.stack(zs, 1), torch.stack(ps, 1), z


LAT_EPS = 1e-3   # LP02 numerical epsilon (about 1e-6 of the typical denominator, which is 700 to 2,000)
LOW_DEN = 10.0   # LP02 low-variance event: denominator below 10 (about 1% of the initial value)


def loss_fn(net, x, pr, a, lw=0.0, shuffle=False, norm="energy"):
    zp, pp, zc = net.rollout(x, pr, a)
    recon = F.mse_loss(net.decode(zc.flatten(0, 1)), x[:, :CTX].flatten(0, 1))
    pix = sum(F.mse_loss(net.decode(zp[:, h]), x[:, CTX + h]) for h in range(HOR)) / HOR
    loss = recon + pix + 0.1 * F.mse_loss(pp, pr[:, CTX:CTX + HOR]); net.last_terms = dict(recon=recon.detach(), pix=pix.detach())
    if lw > 0:   # LP01 latent prediction loss (Round 41, locked): targets are the encodings of the true future frames under the SAME encoder, computed with no gradient
        with torch.no_grad(): zt = net.enc(x[:, CTX:CTX + HOR].flatten(0, 1)).view(x.shape[0], HOR, -1)   # target branch only is stop-gradient; the context encoder and prediction path keep their gradients
        if shuffle: zt = zt.roll(1, 0)                                                                    # control: targets belong to another window of the batch
        if norm == "energy": lat = ((zp - zt) ** 2).sum() / (zt ** 2).sum().clamp(min=1e-8)   # LP01: relative error; the denominator comes from the detached targets, so it carries no gradient
        else:   # LP02 (Round 42, locked): denominator = target variance about the horizon-specific batch mean, plus a fixed epsilon; target, mean and denominator are all detached; numerator is NOT centred
            mu = zt.mean(0, keepdim=True); den = ((zt - mu) ** 2).sum() + LAT_EPS; lat = ((zp - zt) ** 2).sum() / den
            net.mon = dict(den=den.detach(), mean_energy=(mu ** 2).sum(-1).mean().detach(), var_energy=den.detach() / (zt.shape[0] * zt.shape[1]))
        loss = loss + lw * lat; net.last_terms['lat'] = lat.detach(); net.lat_part = lat
    return loss


def files(dd, pats): return sorted(sum([glob.glob(f"{dd}/{p}") for p in pats], []))
TRAIN = {"A": ["A_train_*.npz"], "B": ["B_train_*.npz"]}
EVAL = {"A": ["A_val_*.npz"], "B": ["B_val_*.npz"], "C": ["C_test_*.npz"]}


def train(a):
    dev = a.device; torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    os.makedirs(a.out, exist_ok=True); st_path = f"{a.out}/{a.run}.state.pt"; final = f"{a.out}/{a.run}.pt"
    if os.path.exists(final): print("done already", final); return 0
    t_load = time.time(); sp = {k: Split(files(a.data_dir, TRAIN[k]), dev) for k in a.data}; t_load = time.time() - t_load
    net = Net(blind=a.blind).to(dev)
    if a.init: net.load_state_dict(torch.load(a.init, map_location=dev, weights_only=True)["model"])
    if a.freeze_enc:
        for p in net.enc.parameters(): p.requires_grad_(False)
    opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], 1e-3); step = 0
    if os.path.exists(st_path):
        s = torch.load(st_path, map_location=dev, weights_only=False); net.load_state_dict(s["model"]); opt.load_state_dict(s["opt"]); step = s["step"]; rng = s["rng"]; print("resumed at", step)
    rb = None
    if a.replay:  # replay buffer: fixed 5% of the first-task (A) windows
        spA = Split(files(a.data_dir, TRAIN["A"]), dev); rb = (spA, np.random.default_rng(1000 + a.seed).choice(len(spA.win), int(0.05 * len(spA.win)), replace=False))
    mon_bad = torch.zeros((), device=dev); mon_low = torch.zeros((), device=dev); mon_min = torch.full((), 1e30, device=dev); mon_extra = [0, 0, 0, 0]
    curve = []; t0 = time.time(); t_data = 0.0; losses = []; B = 64; stopped = False; start_step = step; t_steady = None; step_steady = None
    if dev == "cuda": torch.cuda.reset_peak_memory_stats()
    while step < a.steps:
        if a.max_seconds and time.time() - t0 > a.max_seconds: stopped = True; break
        td = time.time()
        if len(a.data) == 1:
            x, pr, ac, _ = sp[a.data[0]].batch(rng.integers(0, len(sp[a.data[0]].win), B))
            if rb is not None:
                x2, pr2, ac2, _ = rb[0].batch(rb[1][rng.integers(0, len(rb[1]), B // 4)])
                x, pr, ac = torch.cat([x[:B - B // 4], x2]), torch.cat([pr[:B - B // 4], pr2]), torch.cat([ac[:B - B // 4], ac2])
        else:
            parts = [sp[k].batch(rng.integers(0, len(sp[k].win), B // len(a.data)))[:3] for k in a.data]
            x, pr, ac = [torch.cat([p[i] for p in parts]) for i in range(3)]
        if dev == "cuda": torch.cuda.synchronize()
        t_data += time.time() - td
        loss = loss_fn(net, x, pr, ac, a.latent_weight, a.latent_shuffle, a.latent_norm); opt.zero_grad()
        mon = getattr(net, "mon", None)
        if mon is not None:   # LP02 monitoring: counters every step (no host sync), gradient magnitudes of the two objectives every 100 steps (extra backward passes, same batch, no rng use)
            mon_bad = mon_bad + (~torch.isfinite(loss)).float(); mon_low = mon_low + (mon["den"] < LOW_DEN).float(); mon_min = torch.minimum(mon_min, mon["den"])
            if (step + 1) % 100 == 0:
                ps = [p for p in net.parameters() if p.requires_grad]; encset = {id(p) for p in net.enc.parameters()}
                g_lat = torch.autograd.grad(a.latent_weight * net.lat_part, ps, retain_graph=True, allow_unused=True); g_tot = torch.autograd.grad(loss, ps, retain_graph=True, allow_unused=True)
                g_pix = [None if gt is None else (gt - (gl if gl is not None else 0)) for gt, gl in zip(g_tot, g_lat)]   # pixel+proprio objective = total minus latent part
                gn = lambda gs, enc_only: float(torch.sqrt(sum((g ** 2).sum() for p, g in zip(ps, gs) if g is not None and (not enc_only or id(p) in encset))))
                mon_extra = [gn(g_pix, False), gn(g_lat, False), gn(g_pix, True), gn(g_lat, True)]
        loss.backward(); opt.step(); step += 1; losses.append(loss.detach())
        if step % 100 == 0:
            row = [step, float(loss.detach())] + [float(v) for v in net.last_terms.values()]
            if mon is not None:
                row += [float(mon["mean_energy"]), float(mon["var_energy"]), float(mon["den"]), float(mon_min), float(mon_low), float(mon_bad)] + mon_extra
                if float(mon_bad) > 0: raise RuntimeError(f"non-finite loss at or before step {step} (LP02 rule: abort, no repair)")
            curve.append(row)
        if step == start_step + 50:
            if dev == 'cuda': torch.cuda.synchronize()
            t_steady, step_steady = time.time(), step  # steady-state rate excludes the first 50 steps of this session (warm-up)
        if step % 500 == 0:
            torch.save(dict(model=net.state_dict(), opt=opt.state_dict(), step=step, rng=rng), st_path)
            print(f"{a.run} step {step} loss {float(torch.stack(losses[-100:]).mean()):.4f} {(step - start_step) / max(1e-9, time.time() - t0):.2f} it/s (this session)", flush=True)
    if dev == "cuda": torch.cuda.synchronize()
    el = time.time() - t0
    ss = (step - step_steady) / (time.time() - t_steady) if t_steady and step > step_steady else None
    info = dict(run=a.run, seed=a.seed, steps_done_total=step, steps_this_session=step - start_step, resumed_from=start_step, session_seconds=round(el, 1),
                steps_per_s_session=round((step - start_step) / el, 2), steps_per_s_steady=round(ss, 2) if ss else None, data_batch_seconds=round(t_data, 1), data_load_seconds=round(t_load, 1),
                peak_vram_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2) if dev == "cuda" else None, last_loss=float(torch.stack(losses[-50:]).mean()) if losses else None)
    print(json.dumps(info))
    if stopped:
        torch.save(dict(model=net.state_dict(), opt=opt.state_dict(), step=step, rng=rng), st_path); json.dump(info, open(f"{a.out}/{a.run}.partial.json", "w")); return 3
    torch.save(dict(model=net.state_dict(), info=info), final); json.dump(dict(info, curve_columns=["step", "total"] + (["recon", "pix"] + (["lat"] if a.latent_weight > 0 else []) + (["mean_energy", "var_energy", "den", "den_min_so_far", "low_events_so_far", "nonfinite_so_far", "gnorm_pix", "gnorm_lat", "gnorm_pix_enc", "gnorm_lat_enc"] if a.latent_norm == "var" else [])), curve=curve), open(f"{a.out}/{a.run}.train.json", "w"))
    if os.path.exists(st_path): os.remove(st_path)
    return 0


def contact_flags(sp):
    """per-window privileged labels (evaluation only): contact, drawer_moves, block_moves, placement."""
    P = sp.priv; f0 = sp.win[:, 0]; last = f0 + CTX - 1; end = f0 + CTX + HOR - 1
    hand = P[last, :3]; blk = P[last, 4:7]; drw = P[last, 7:10]
    nb = np.linalg.norm(hand - blk, axis=1) < 0.06; nh = np.linalg.norm(hand - (drw + np.array([0, -0.16, 0])), axis=1) < 0.06
    nb = np.where(np.isnan(nb), False, nb); nh = np.where(np.isnan(nh), False, nh)
    dmove = np.nan_to_num(np.linalg.norm(P[end, 7:10] - P[last, 7:10], axis=1)) > 1e-3
    bmove = np.nan_to_num(np.linalg.norm(P[end, 4:7] - P[last, 4:7], axis=1)) > 1e-3
    near_drw = np.nan_to_num(np.linalg.norm(P[end, 4:6] - P[end, 7:9], axis=1), nan=9) < 0.12
    return dict(contact=nb | nh | dmove | bmove, drawer_moves=dmove, block_moves=bmove, placement=near_drw & (bmove | nb), free=~(nb | nh | dmove | bmove))


# evaluation-only object-region masks (never used in training): drawer = green pixels of the ground-truth/last frame; block = disc of radius 4 px around the
# camera projection of the privileged block position. Camera parameters are fixed in all three scenes (read once from the simulator).
CAMS = [(np.array([0, 0.6, 1.2]), np.eye(3), 50.0), (np.array([0, 1.3, 0.4]), np.array([[-1, 0, 0], [0, -0.3162, 0.9487], [0, 0.9487, 0.3162]]), 65.0)]


def object_region(x_last, x_gt, p_last, p_gt, dev):
    """x_* (B,6,64,64) in [0,1]; p_* (B,3) privileged block positions (NaN if absent). Returns bool (B,64,64)."""
    B = x_last.shape[0]; yy, xx = torch.meshgrid(torch.arange(64, device=dev).float(), torch.arange(64, device=dev).float(), indexing="ij"); reg = torch.zeros(B, 64, 64, dtype=torch.bool, device=dev)
    for ci, (pos, R, fov) in enumerate(CAMS):
        f = 32 / np.tan(np.deg2rad(fov) / 2)
        for xi, pp in ((x_last, p_last), (x_gt, p_gt)):
            c = xi[:, 3 * ci:3 * ci + 3]; reg |= (c[:, 1] - c[:, 0] > 25 / 255) & (c[:, 1] - c[:, 2] > 10 / 255)
            pc = (torch.from_numpy(pp.astype(np.float32)).to(dev) - torch.from_numpy(pos.astype(np.float32)).to(dev)) @ torch.from_numpy(R.astype(np.float32)).to(dev)
            u = 32 + f * pc[:, 0] / (-pc[:, 2]); v = 32 - f * pc[:, 1] / (-pc[:, 2]); u = torch.nan_to_num(u, nan=-99.); v = torch.nan_to_num(v, nan=-99.)
            reg |= ((xx[None] - u[:, None, None]) ** 2 + (yy[None] - v[:, None, None]) ** 2) <= 16
    return reg


@torch.no_grad()
def evaluate(net, sp, bs=256):
    net.eval(); dev = sp.dev; N = len(sp.win); out = {k: [] for k in ("num", "cnum", "full", "cfull", "mfrac", "pmse", "zp", "zr", "zl", "onum", "ocnum")}
    for s in range(0, N, bs):
        x, pr, ac, _ = sp.batch(np.arange(s, min(N, s + bs))); zp, pp, zc = net.rollout(x, pr, ac); last = x[:, CTX - 1]
        num, cnum, full, cfull, mf, onum, ocnum = [], [], [], [], [], [], []; b_ = sp.win[np.arange(s, min(N, s + bs))]
        for h in range(HOR):
            gt = x[:, CTX + h]; pred = net.decode(zp[:, h]); m = ((gt - last).abs().amax(1) > 0.05).float()
            num.append((((pred - gt) ** 2).mean(1) * m).sum((1, 2))); cnum.append((((last - gt) ** 2).mean(1) * m).sum((1, 2)))
            full.append(((pred - gt) ** 2).mean((1, 2, 3))); cfull.append(((last - gt) ** 2).mean((1, 2, 3))); mf.append(m.mean((1, 2)))
            reg = object_region(last, gt, sp.priv[b_[:, 0] + CTX - 1, 4:7], sp.priv[b_[:, 0] + CTX + h, 4:7], dev).float()
            onum.append((((pred - gt) ** 2).mean(1) * m * reg).sum((1, 2))); ocnum.append((((last - gt) ** 2).mean(1) * m * reg).sum((1, 2)))
        for k, v in (("num", num), ("cnum", cnum), ("full", full), ("cfull", cfull), ("mfrac", mf), ("onum", onum), ("ocnum", ocnum)): out[k].append(torch.stack(v, 1).cpu())
        out["pmse"].append(((pp - pr[:, CTX:CTX + HOR]) ** 2).mean(2).cpu()); out["zp"].append(zp[:, -1].cpu()); out["zl"].append(zc[:, -1].cpu())
        zr = net.enc(x[:, CTX + HOR - 1]); out["zr"].append(zr.cpu())
    return {k: torch.cat(v).numpy() for k, v in out.items()}


def fit_probe(net, sp, kind, steps=1500, seed=0):
    """evaluation-only probe: detached real-frame latent -> object position (A: drawer, B: block). Gradients never reach net."""
    sl = slice(7, 10) if kind == "drawer" else slice(4, 7); dev = sp.dev; torch.manual_seed(seed); rng = np.random.default_rng(seed)
    probe = nn.Sequential(nn.Linear(ZD, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 3)).to(dev); opt = torch.optim.Adam(probe.parameters(), 1e-3)
    ok = np.where(~np.isnan(sp.priv[sp.win[:, 0] + CTX + HOR - 1, sl.start]))[0]
    with torch.no_grad(): net.eval()
    for _ in range(steps):
        idx = ok[rng.integers(0, len(ok), 256)]; x, _, _, b = sp.batch(idx)
        with torch.no_grad(): z = net.enc(x[:, CTX + HOR - 1])
        y = torch.from_numpy(sp.priv[b[:, 0] + CTX + HOR - 1, sl]).to(dev); loss = F.mse_loss(probe(z), y); opt.zero_grad(); loss.backward(); opt.step()
    return probe, sl


def episode_sums(sp, vals, mask):
    e = sp.ep; out = np.zeros((sp.n_ep, vals.shape[1])) if vals.ndim == 2 else np.zeros(sp.n_ep)
    np.add.at(out, e[mask], vals[mask]); return out


def do_eval(a):
    dev = a.device; ck = torch.load(a.ckpt, map_location=dev, weights_only=True); net = Net(blind=a.blind).to(dev); net.load_state_dict(ck["model"]); net.eval(); res = {"ckpt": a.ckpt}
    probes = {}
    for k, kind in (("A", "drawer"), ("B", "block")):
        probes[kind] = fit_probe(net, Split(files(a.data_dir, TRAIN[k]), dev), kind)
    for k in ("A", "B", "C"):
        sp = Split(files(a.data_dir, EVAL[k]), dev); r = evaluate(net, sp); fl = contact_flags(sp); sums = {}
        regimes = {"all": np.ones(len(sp.win), bool), **{n: v for n, v in fl.items()}}
        for rn, m in regimes.items():
            d = dict(n_windows=int(m.sum()))
            for key in ("num", "cnum", "full", "cfull", "pmse", "onum", "ocnum"): d[key] = episode_sums(sp, r[key], m).tolist()
            d["static_windows"] = episode_sums(sp, (r["mfrac"][:, -1] < 0.001).astype(float), m).tolist()
            d["static_full"] = episode_sums(sp, (r["full"] * (r["mfrac"] < 0.001)), m).tolist(); d["static_cfull"] = episode_sums(sp, (r["cfull"] * (r["mfrac"] < 0.001)), m).tolist()
            sums[rn] = d
        # probe errors (object position), predicted vs real latent vs copy-last latent, per-episode sums of squared error
        for kind in ("drawer", "block"):
            probe, sl = probes[kind]; end = sp.win[:, 0] + CTX + HOR - 1; y = sp.priv[end, sl]; okm = ~np.isnan(y[:, 0])
            with torch.no_grad(): P = {n: probe(torch.from_numpy(r[n]).to(dev)).cpu().numpy() for n in ("zp", "zr", "zl")}
            for n, lab in (("zp", "pred"), ("zr", "floor"), ("zl", "copylast")):
                err = np.where(okm, ((P[n] - np.nan_to_num(y)) ** 2).sum(1), 0.0)
                for rn, m in regimes.items(): sums[rn][f"probe_{kind}_{lab}"] = episode_sums(sp, err[:, None], m & okm)[:, 0].tolist()
        res[k] = sums
    # matched-start branches
    for t in ("A", "B", "C"):
        bf = f"{a.branch_dir}/{t}_branch.npz"
        if not os.path.exists(bf): continue
        d = np.load(bf); n = len(d["seed"]); img = torch.from_numpy(d["img"]).to(dev); pr = torch.from_numpy(scale_proprio(d["proprio"].astype(np.float32))).to(dev); ac = torch.from_numpy(d["action"]).to(dev)
        with torch.no_grad():
            x = img[:, :CTX + HOR].permute(0, 1, 4, 2, 3).float() / 255.; zp, pp, zc = net.rollout(x, pr[:, :CTX + HOR], ac[:, :CTX + HOR - 1]); gt = x[:, CTX + HOR - 1]; pred = net.decode(zp[:, -1]); last = x[:, CTX - 1]
            m = ((gt - last).abs().amax(1) > 0.05).float(); num = (((pred - gt) ** 2).mean(1) * m).sum((1, 2)).cpu().numpy(); cnum = (((last - gt) ** 2).mean(1) * m).sum((1, 2)).cpu().numpy()
        # hand displacement (unscaled proprio positions) predicted by the proprio head vs true, over frames CTX-1 -> CTX+HOR-1
        ph = pp[:, -1, :3].cpu().numpy() * 0.3; th = pr[:, CTX + HOR - 1, :3].cpu().numpy() * 0.3; lh = pr[:, CTX - 1, :3].cpu().numpy() * 0.3
        P = d["priv"]; contact = []
        for i in range(n):
            s0 = P[i, CTX - 1]; hand = s0[:3]; c = (not np.isnan(s0[4]) and np.linalg.norm(hand - s0[4:7]) < 0.06) or (not np.isnan(s0[7]) and np.linalg.norm(hand - (s0[7:10] + np.array([0, -0.16, 0]))) < 0.06); contact.append(bool(c))
        res["branch_" + t] = dict(seed=d["seed"].tolist(), t0=d["t0"].tolist(), alt=d["alt"].tolist(), contact=contact, num=num.tolist(), cnum=cnum.tolist(),
                                  pred_disp=(ph - lh).tolist(), true_disp=(th - lh).tolist())
    json.dump(res, open(a.out, "w")); print("saved", a.out)


def rel_ci(per_seed_pairs, nboot=1000, seed=0):
    """per_seed_pairs: list over seeds of (numerator_per_episode, denominator_per_episode). Returns per-seed point values and seed-mean with bootstrap CI.
    Value = 1 - sum(num)/sum(den) (improvement) -- caller passes sign convention."""
    rng = np.random.default_rng(seed); pts = [1 - n.sum() / d.sum() for n, d in per_seed_pairs]; boots = []
    for _ in range(nboot):
        v = []
        for n, d in per_seed_pairs:
            i = rng.integers(0, len(n), len(n)); v.append(1 - n[i].sum() / d[i].sum())
        boots.append(np.mean(v))
    return dict(per_seed=[float(x) for x in pts], mean=float(np.mean(pts)), ci95=[float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))])


def report(a):
    R = {}
    for f in sorted(glob.glob(a.dir + "/eval_*.json")):
        n = os.path.basename(f)[5:-5]; R[n] = json.load(open(f))
    seeds = sorted({k.rsplit("_s", 1)[1] for k in R}); out = {"seeds": seeds}
    g = lambda cond, s, task, reg, key: np.array(R[f"{cond}_s{s}"][task][reg][key])
    def imp(c1, c0, task, reg, key="num"):  # 1 - model/reference
        return rel_ci([(g(c1, s, task, reg, key), g(c0, s, task, reg, key)) for s in seeds])
    G0 = {}
    for task, cond, blind in (("A", "Aonly", "Aonly_blind"), ("B", "Bonly", "Bonly_blind")):
        G0[f"vs_copylast_{task}"] = imp(cond, cond, task, "all") if False else rel_ci([(g(cond, s, task, "all", "num")[:, 2], g(cond, s, task, "all", "cnum")[:, 2]) for s in seeds])
        G0[f"vs_blind_contact_{task}"] = rel_ci([(g(cond, s, task, "contact", "num")[:, 2], g(blind, s, task, "contact", "num")[:, 2]) for s in seeds])
        G0[f"vs_blind_all_{task}"] = rel_ci([(g(cond, s, task, "all", "num")[:, 2], g(blind, s, task, "all", "num")[:, 2]) for s in seeds])
    has_ft = all(f"FT_s{s}" in R for s in seeds)
    if has_ft:
        G1 = rel_ci([(g("Aonly", s, "A", "all", "num")[:, 2], g("FT", s, "A", "all", "num")[:, 2]) for s in seeds])  # 1 - A1/FT ; convert below
        inc = [g("FT", s, "A", "all", "num")[:, 2].sum() / g("Aonly", s, "A", "all", "num")[:, 2].sum() - 1 for s in seeds]
        rng = np.random.default_rng(0); boots = []
        for _ in range(1000):
            v = []
            for s in seeds:
                f_, a_ = g("FT", s, "A", "all", "num")[:, 2], g("Aonly", s, "A", "all", "num")[:, 2]; i = rng.integers(0, len(f_), len(f_)); v.append(f_[i].sum() / a_[i].sum() - 1)
            boots.append(np.mean(v))
    out["G0"] = G0
    if has_ft: out["G1_increase_in_A_error_after_B"] = dict(per_seed=[float(x) for x in inc], mean=float(np.mean(inc)), ci95=[float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))])
    # branches: within-group correlation of predicted vs true hand displacement
    for t in ("A", "B", "C"):
        key = "branch_" + t; rows = {}
        for cond in ("Aonly", "Bonly", "Aonly_blind", "Bonly_blind", "FT", "FZ", "RP", "Joint"):
            cs = []
            for s in seeds:
                if f"{cond}_s{s}" not in R or key not in R[f"{cond}_s{s}"]: continue
                b = R[f"{cond}_s{s}"][key]; grp = {}
                for i, (sd, t0) in enumerate(zip(b["seed"], b["t0"])): grp.setdefault((sd, t0), []).append(i)
                pc, tc = [], []
                for (sd, t0), ix in grp.items():
                    if not b["contact"][ix[0]]: continue
                    p = np.array(b["pred_disp"])[ix]; tr = np.array(b["true_disp"])[ix]; pc.append((p - p.mean(0)).ravel()); tc.append((tr - tr.mean(0)).ravel())
                pc, tc = np.concatenate(pc), np.concatenate(tc); cs.append(float(np.corrcoef(pc, tc)[0, 1]) if pc.std() > 1e-9 else 0.0)
            if cs: rows[cond] = dict(per_seed=cs, mean=float(np.mean(cs)))
        out[key + "_contact_hand_disp_corr"] = rows
    json.dump(out, open(a.dir + "/report.json", "w"), indent=1); print(json.dumps(out, indent=1))


@torch.no_grad()
def do_examples(a):
    """qualitative examples: best and worst horizon-3 windows (by model/copy-last masked-error ratio) among contact windows with >=100 moving pixels."""
    dev = a.device; ck = torch.load(a.ckpt, map_location=dev, weights_only=True); net = Net(blind=a.blind).to(dev); net.load_state_dict(ck["model"]); net.eval(); out = {}
    for k in ("A", "B"):
        sp = Split(files(a.data_dir, EVAL[k]), dev); r = evaluate(net, sp); fl = contact_flags(sp)
        ratio = r["num"][:, 2] / np.maximum(r["cnum"][:, 2], 1e-9); ok = fl["contact"] & (r["mfrac"][:, 2] * 4096 >= 100); idx = np.where(ok)[0]
        order = idx[np.argsort(ratio[idx])]; pick = np.concatenate([order[:4], order[-4:]]); x, pr, ac, _ = sp.batch(pick); zp, pp, zc = net.rollout(x, pr, ac)
        out[k + "_last"] = (x[:, CTX - 1] * 255).byte().cpu().numpy(); out[k + "_gt"] = (x[:, CTX + HOR - 1] * 255).byte().cpu().numpy()
        out[k + "_pred"] = (net.decode(zp[:, -1]) * 255).byte().cpu().numpy(); out[k + "_ratio"] = ratio[pick]; out[k + "_idx"] = pick
    np.savez_compressed(a.out, **out); print("saved", a.out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("mode"); p.add_argument("--run"); p.add_argument("--seed", type=int, default=0); p.add_argument("--init"); p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--data", default="A"); p.add_argument("--blind", action="store_true"); p.add_argument("--freeze-enc", action="store_true"); p.add_argument("--replay", action="store_true"); p.add_argument("--latent-weight", type=float, default=0.0); p.add_argument("--latent-shuffle", action="store_true"); p.add_argument("--latent-norm", default="energy", choices=["energy", "var"])
    p.add_argument("--max-seconds", type=float, default=0); p.add_argument("--out", default="runs"); p.add_argument("--data-dir", default="data"); p.add_argument("--branch-dir", default="data_br")
    p.add_argument("--ckpt"); p.add_argument("--dir"); p.add_argument("--device", default="cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    a = p.parse_args(); a.data = list(a.data.replace("AB", "A,B").split(",")) if a.data != "AB" else ["A", "B"]
    if a.device == "cuda": torch.backends.cudnn.benchmark = True; torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    if a.mode == "train": sys.exit(train(a))
    elif a.mode == "eval": do_eval(a)
    elif a.mode == "report": report(a)
    elif a.mode == "examples": do_examples(a)
