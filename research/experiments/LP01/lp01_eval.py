"""LP01 evaluation of one checkpoint (locked in Round 41; see protocol.md). Evaluation only; no representation update from any readout.
Usage: python lp01_eval.py --ckpt X.pt --task A|B --cond P|L1|L10|M --seed S --out X.json --data-dir D --branch-dir DB --device cuda [--posthoc]
Fit set: 3,000 windows from TRAINING episodes (fixed rng); scoring set: validation episodes (stride 2). Readouts, moment matching and post-hoc decoders never see scoring episodes."""
import sys, os, json, argparse, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "OC01"))
import oc01_baselines as ob
CTX = ob.CTX; H = 8
NAMES = [f"{cam}_{o}_{k}" for cam in ("top", "front") for o in ("arm", "drawer") for k in ("x", "y", "size")]
PRIMARY = {"A": [0, 1, 3, 6, 9], "B": [0, 1, 6, 7]}     # top_arm_x, top_arm_y, top_drawer_x, front_arm_x, front_drawer_x | top_arm_x, top_arm_y, front_arm_x, front_arm_y
H3 = 2                                                  # index of the horizon-3 prediction (frame CTX+2)
LAMBDA = 1.0

def feats(x):   # image-derived observable features of TRUE frames (6-ch tensors in [0,1]); nan where the object is absent
    f = []; yy, xx = torch.meshgrid(torch.arange(64., device=x.device) / 64, torch.arange(64., device=x.device) / 64, indexing="ij")
    for ci in range(2):
        c = x[:, 3 * ci:3 * ci + 3]; arm = (c[:, 0] > .45) & (c[:, 1] < .3) & (c[:, 2] < .3); grn = ((c[:, 1] - c[:, 0]) > 25 / 255) & ((c[:, 1] - c[:, 2]) > 10 / 255)
        for m in (arm, grn):
            n = m.sum((1, 2)).float(); cx = (m * xx).sum((1, 2)) / n.clamp(min=1); cy = (m * yy).sum((1, 2)) / n.clamp(min=1)
            cx[n == 0] = float("nan"); cy[n == 0] = float("nan"); f += [cx, cy, (n / 4096).sqrt()]
    return torch.stack(f, 1)

def ridge(X, Y):
    mu, sd = X.mean(0), X.std(0) + 1e-6; Z = np.c_[(X - mu) / sd, np.ones(len(X))]; W = np.linalg.solve(Z.T @ Z + LAMBDA * np.eye(Z.shape[1]), Z.T @ Y)
    return lambda Q: np.c_[(Q - mu) / sd, np.ones(len(Q))] @ W
def r2(y, p): return float(1 - ((y - p) ** 2).sum() / max(((y - y.mean()) ** 2).sum(), 1e-12))

@torch.no_grad()
def collect(net, sp, idx, dev, bs=128):
    """per window: encoded and predicted latents (B,H,Z), true-frame features (B,H,12), decoded-prediction / copy-last / encoded-decode pixel MSE per horizon, substitution errors, re-anchoring errors"""
    O = {k: [] for k in ("ZE", "ZP", "F", "pe_pred", "pe_copy", "pe_enc", "sub_P", "sub_E", "reanch", "openloop")}
    for i in range(0, len(idx), bs):
        x, pr, ac, _ = sp.batch(idx[i:i + bs]); B = len(x); zp, pp, zc = net.rollout(x, pr, ac)
        ze = net.enc(x[:, CTX:CTX + H].flatten(0, 1)).view(B, H, -1); tr = x[:, CTX:CTX + H]
        mse = lambda a, b: ((a - b) ** 2).mean((-3, -2, -1))
        dp = net.decode(zp.flatten(0, 1)).view(B, H, 6, 64, 64); de = net.decode(ze.flatten(0, 1)).view(B, H, 6, 64, 64)
        O["ZE"].append(ze.cpu()); O["ZP"].append(zp.cpu()); O["F"].append(torch.stack([feats(x[:, CTX + h]) for h in range(H)], 1).cpu())
        O["pe_pred"].append(mse(dp, tr).cpu()); O["pe_enc"].append(mse(de, tr).cpu()); O["pe_copy"].append(mse(x[:, CTX - 1:CTX].expand(-1, H, -1, -1, -1), tr).cpu())
        # substitution (target = frame t+2 = x[:,CTX+1]); contexts: older two are encoded observations in both conditions; actions and the older proprio are identical;
        # only the NEWEST context differs: P = predicted latent z^_{t+1} and predicted proprio p^_{t+1} (standard rollout step 2); E = encoded observation of frame t+1 (x[:,CTX]) and its observed proprio pr[:,CTX]
        z = net.enc(x[:, :CTX].flatten(0, 1)).view(B, CTX, -1); a_ctx = ac[:, 1:CTX + 1]
        step = lambda zs, ps, acs: zs[-1] + net.dyn(torch.cat([torch.cat([zs[k], acs[:, k], ps[k]], -1) for k in range(CTX)], -1))
        z1 = zp[:, 0]; p1 = pp[:, 0]; zP2 = step([z[:, 1], z[:, 2], z1], [pr[:, 1], pr[:, 2], p1], a_ctx); zE2 = step([z[:, 1], z[:, 2], ze[:, 0]], [pr[:, 1], pr[:, 2], pr[:, CTX]], a_ctx)
        O["sub_P"].append(mse(net.decode(zP2), x[:, CTX + 1]).cpu()); O["sub_E"].append(mse(net.decode(zE2), x[:, CTX + 1]).cpu())
        # re-anchoring: open loop for 4 steps; then replace ONLY the newest context latent (z^_{t+4} -> encoded observation of frame t+4) and the newest proprio (p^_{t+4} -> observed proprio of frame t+4); older contexts stay predicted; continue to t+8
        cz = [z[:, k] for k in range(CTX)]; cp = [pr[:, k] for k in range(CTX)]; ca = [ac[:, k] for k in range(CTX)]; outs = []
        for h in range(H):
            zn = step(cz, cp, torch.stack(ca, 1)); pn = net.phead(zn)
            if h == 3: zn = ze[:, 3]; pn = pr[:, CTX + 3]
            outs.append(zn); cz = cz[1:] + [zn]; cp = cp[1:] + [pn]; ca = ca[1:] + [ac[:, CTX + h] if CTX + h < ac.shape[1] else ac[:, -1]]
        outs = torch.stack(outs, 1); O["reanch"].append(mse(net.decode(outs[:, 4:].flatten(0, 1)).view(B, 4, 6, 64, 64), tr[:, 4:]).cpu()); O["openloop"].append(O["pe_pred"][-1][:, 4:])
    return {k: torch.cat(v).numpy() for k, v in O.items()}

def readouts(Zf_e, Zf_p, Ff, Zs_e, Zs_p, Fs, cols):
    """fit on fit-set latents, score on scoring-set latents. Returns per target: EE, EP (raw), EPmm (moment matched with FIT-set statistics), PP"""
    mu_e, sd_e, mu_p, sd_p = Zf_e.mean(0), Zf_e.std(0) + 1e-6, Zf_p.mean(0), Zf_p.std(0) + 1e-6; Zs_pm = (Zs_p - mu_p) / sd_p * sd_e + mu_e; out = {}
    for j in cols:
        a = ~np.isnan(Ff[:, j]); b = ~np.isnan(Fs[:, j])
        if a.sum() < 100 or b.sum() < 100: out[j] = None; continue
        fE = ridge(Zf_e[a], Ff[a, j:j + 1]); fP = ridge(Zf_p[a], Ff[a, j:j + 1]); y = Fs[b, j:j + 1]
        out[j] = dict(EE=r2(y, fE(Zs_e[b])), EP=r2(y, fE(Zs_p[b])), EPmm=r2(y, fE(Zs_pm[b])), PP=r2(y, fP(Zs_p[b])), n_score=int(b.sum()))
    return out

def branch_corr(net, task, bdir, dev):
    f = f"{bdir}/{task}_branch.npz"
    if not os.path.exists(f): return None
    old = ob.HOR; ob.HOR = 3; HOR = 3
    try:
        d = np.load(f); img = torch.from_numpy(d["img"]).to(dev); pr = torch.from_numpy(ob.scale_proprio(d["proprio"].astype(np.float32))).to(dev); ac = torch.from_numpy(d["action"]).to(dev)
        with torch.no_grad():
            x = img[:, :CTX + HOR].permute(0, 1, 4, 2, 3).float() / 255.; zp, pp, zc = net.rollout(x, pr[:, :CTX + HOR], ac[:, :CTX + HOR - 1])
        ph = pp[:, -1, :3].cpu().numpy() * 0.3; th = pr[:, CTX + HOR - 1, :3].cpu().numpy() * 0.3; lh = pr[:, CTX - 1, :3].cpu().numpy() * 0.3; P = d["priv"]; grp = {}
        for i, (sd, t0) in enumerate(zip(d["seed"], d["t0"])): grp.setdefault((int(sd), int(t0)), []).append(i)
        pc, tc = [], []
        for (sd, t0), ix in grp.items():
            s0 = P[ix[0], CTX - 1]; hand = s0[:3]
            c = (not np.isnan(s0[4]) and np.linalg.norm(hand - s0[4:7]) < 0.06) or (not np.isnan(s0[7]) and np.linalg.norm(hand - (s0[7:10] + np.array([0, -0.16, 0]))) < 0.06)
            if not c: continue
            p = (ph - lh)[ix]; t = (th - lh)[ix]; pc.append((p - p.mean(0)).ravel()); tc.append((t - t.mean(0)).ravel())
        pc, tc = np.concatenate(pc), np.concatenate(tc); return float(np.corrcoef(pc, tc)[0, 1]) if pc.std() > 1e-9 else 0.0
    finally: ob.HOR = old

def posthoc_decoder(net, spf, fit_frames, dev, seed, steps=2000):
    """fresh decoder (same architecture) fitted on ENCODED latents of training frames only (frozen encoder); returns a decode function"""
    torch.manual_seed(7000 + seed); fresh = ob.Net().to(dev); params = list(fresh.dec_fc.parameters()) + list(fresh.dec.parameters()); opt = torch.optim.AdamW(params, 1e-3); rng = np.random.default_rng(7000 + seed)
    for _ in range(steps):
        fi = torch.from_numpy(rng.choice(fit_frames, 64)).to(dev); x = spf.img[fi].permute(0, 3, 1, 2).float() / 255.
        with torch.no_grad(): z = net.enc(x)
        loss = F.mse_loss(fresh.decode(z), x); opt.zero_grad(); loss.backward(); opt.step()
    return fresh.decode

def main():
    p = argparse.ArgumentParser(); p.add_argument("--ckpt"); p.add_argument("--task"); p.add_argument("--cond"); p.add_argument("--seed", type=int); p.add_argument("--out"); p.add_argument("--data-dir", default="data"); p.add_argument("--branch-dir", default="data_br")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu"); p.add_argument("--posthoc", action="store_true"); a = p.parse_args(); dev = a.device
    ob.HOR = H; net = ob.Net().to(dev); net.load_state_dict(torch.load(a.ckpt, map_location=dev, weights_only=True)["model"]); net.eval(); T = a.task
    spf = ob.Split(ob.files(a.data_dir, ob.TRAIN[T]), dev); sps = ob.Split(ob.files(a.data_dir, ob.EVAL[T]), dev)
    fit_idx = np.random.default_rng(0).choice(len(spf.win), 3000, replace=False); sc_idx = np.arange(0, len(sps.win), 2)
    assert set(ob.files(a.data_dir, ob.TRAIN[T])).isdisjoint(ob.files(a.data_dir, ob.EVAL[T]))
    Cf = collect(net, spf, fit_idx, dev); Cs = collect(net, sps, sc_idx, dev); ep = sps.ep[sc_idx]; n_ep = int(ep.max()) + 1
    R = dict(task=T, cond=a.cond, seed=a.seed, n_fit=len(fit_idx), n_score=len(sc_idx), n_score_episodes=int(len(np.unique(ep))), primary=PRIMARY[T], names=NAMES)
    cols = list(range(12)); ro = readouts(Cf["ZE"][:, H3], Cf["ZP"][:, H3], Cf["F"][:, H3], Cs["ZE"][:, H3], Cs["ZP"][:, H3], Cs["F"][:, H3], cols)
    R["readout_h3"] = {NAMES[j]: v for j, v in ro.items()}
    for hh in (0, 7): R[f"readout_h{hh + 1}"] = {NAMES[j]: v for j, v in readouts(Cf["ZE"][:, hh], Cf["ZP"][:, hh], Cf["F"][:, hh], Cs["ZE"][:, hh], Cs["ZP"][:, hh], Cs["F"][:, hh], PRIMARY[T]).items()}
    # privileged probes (evaluation only; reported separately, never used for training): hand position, and drawer y for A. Block position is excluded (not measurable at 64 px)
    def priv(sp, idx): fi = sp.win[idx, 0] + CTX + H3; return sp.priv[fi][:, [0, 1, 2, 8]].astype(np.float64)
    Pf, Ps = priv(spf, fit_idx), priv(sps, sc_idx); R["privileged_h3"] = {n: v for n, v in zip(("hand_x", "hand_y", "hand_z", "drawer_y"), [readouts(Cf["ZE"][:, H3], Cf["ZP"][:, H3], Pf, Cs["ZE"][:, H3], Cs["ZP"][:, H3], Ps, [j]).get(j) for j in range(4)]) if not (n == "drawer_y" and T == "B")}
    # pixel errors per horizon, per-episode sums (for bootstrap)
    bc = lambda v: np.stack([np.bincount(ep, weights=v[:, h], minlength=n_ep) for h in range(v.shape[1])], 1)
    R["n_win_per_ep"] = np.bincount(ep, minlength=n_ep).tolist()
    for k in ("pe_pred", "pe_copy", "pe_enc", "reanch", "openloop"): R[k + "_ep_sums"] = bc(Cs[k]).tolist()
    for k in ("sub_P", "sub_E"): R[k + "_ep_sums"] = np.bincount(ep, weights=Cs[k], minlength=n_ep).tolist()
    R["consistency_check_sub_P_vs_step2"] = float(np.abs(Cs["sub_P"] - Cs["pe_pred"][:, 1]).max())
    R["branch_corr"] = branch_corr(net, T, a.branch_dir, dev); ob.HOR = H
    if a.posthoc:
        fit_frames = np.unique(np.concatenate([spf.win[fit_idx, 0] + k for k in range(CTX + H)])); dec = posthoc_decoder(net, spf, fit_frames, dev, a.seed); out = {}
        with torch.no_grad():
            for nm, Z, hh in (("pred_h3", Cs["ZP"], 2), ("pred_h8", Cs["ZP"], 7), ("enc_h3", Cs["ZE"], 2)):
                tgt = []; e = []
                for i in range(0, len(sc_idx), 128):
                    x, _, _, _ = sps.batch(sc_idx[i:i + 128]); z = torch.from_numpy(Z[i:i + 128, hh]).to(dev); e.append(((dec(z) - x[:, CTX + hh]) ** 2).mean((1, 2, 3)).cpu())
                out[nm] = float(torch.cat(e).mean())
        R["posthoc_decoder_mse"] = out
    json.dump(R, open(a.out, "w")); print("saved", a.out, "check", R["consistency_check_sub_P_vs_step2"])

if __name__ == "__main__": main()
