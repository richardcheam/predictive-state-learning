"""WM01-A: predicting informative physical experience with the frozen official LeWM PushT checkpoint (protocol: wm01a_protocol.md).
Usage: wm01a.py CKPT_DIR WORKDIR collect {pilot|eval} [N_MODEL_STEPS]   -> env + encoder pass, saves WORKDIR/{pilot,eval}.npz
       wm01a.py CKPT_DIR WORKDIR lock                                  -> pilot analysis, writes locked config (research dir)
       wm01a.py CKPT_DIR WORKDIR analyze {pilot|eval}                  -> scores, metrics, bootstrap
No training. Frozen model; key renaming only."""
import json, re, resource, sys, time
import numpy as np, torch, torch.nn.functional as F
import hydra
from omegaconf import OmegaConf
from scipy.stats import rankdata
from stable_worldmodel.envs.pusht.env import PushT

CK, WD, MODE = sys.argv[1], sys.argv[2], sys.argv[3]
HERE = "research/experiments/WM01"
torch.set_num_threads(4)
FS, K = 5, 24
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
WORLDS = {"w0": {}, "w005": {"damping": 0.05}, "w03": {"damping": 0.3}}


def load_model():
    cfg = OmegaConf.create(json.load(open(f"{CK}/config.json"))); m = hydra.utils.instantiate(cfg)
    sd = torch.load(f"{CK}/weights.pt", map_location="cpu", weights_only=True)
    def remap(k):
        k = re.sub(r"^encoder\.encoder\.layer\.(\d+)\.attention\.attention\.(query|key|value)\.", lambda g: f"encoder.layers.{g[1]}.attention.{g[2][0]}_proj.", k)
        k = re.sub(r"^encoder\.encoder\.layer\.(\d+)\.attention\.output\.dense\.", r"encoder.layers.\1.attention.o_proj.", k)
        k = re.sub(r"^encoder\.encoder\.layer\.(\d+)\.intermediate\.dense\.", r"encoder.layers.\1.mlp.fc1.", k)
        k = re.sub(r"^encoder\.encoder\.layer\.(\d+)\.output\.dense\.", r"encoder.layers.\1.mlp.fc2.", k)
        return re.sub(r"^encoder\.encoder\.layer\.", "encoder.layers.", k)
    m.load_state_dict({remap(k): v for k, v in sd.items()}, strict=True); m.eval(); return m


def embed_frames(model, frames):  # frames (N,224,224,3) uint8 -> (N,192)
    out = []
    for i in range(0, len(frames), 64):
        x = torch.from_numpy(np.stack(frames[i:i + 64])).permute(0, 3, 1, 2).float().div(255); x = ((x - MEAN) / STD)[:, None]
        with torch.no_grad(): out.append(model.encode({"pixels": x})["emb"][:, 0])
    return torch.cat(out).numpy()


def wrap(a): return (a + np.pi) % (2 * np.pi) - np.pi


def make_env(seed, kw):
    e = PushT(**kw); e.reset(seed=seed); return e


def warmup(seed, tries=10):
    for t in range(tries):
        rng = np.random.default_rng(50_000 + 100 * seed + t); e = make_env(seed, {}); b0 = np.array(e.block.position); A = []
        for _ in range(2 * FS):
            a = rng.uniform(-1, 1, 2) * 0.5; A.append(a.astype(np.float32)); e.step(a)
        if np.linalg.norm(np.array(e.block.position) - b0) < 1e-6: return np.stack(A)
    return None


def run_actions(env, acts, record=False):
    pos = []
    for a in acts:
        env.step(a)
        if record: pos.append((*env.block.position, env.block.angle))
    return np.array(pos)


def propose(seed, warm, n):
    """Candidate open-loop action sequences (K, n*FS, 2). Closed-loop in a scratch default world, replayed open-loop elsewhere."""
    rng = np.random.default_rng(70_000 + seed); T = n * FS; out = []; meta = []
    for i in range(K):
        e = make_env(seed, {}); run_actions(e, warm)
        if i < 16:
            th = (i % 8) * np.pi / 4; v = (0.4, 1.0)[i // 8]; d = int(rng.integers(2, n + 1)); b = np.array(e.block.position); wp = b + 70 * np.array([np.cos(th), np.sin(th)]); ph = 0; A = []
            for t in range(T):
                if t >= d * FS: a = np.zeros(2)
                else:
                    p = np.array(e.agent.position); tgt = wp if ph == 0 else np.array(e.block.position)
                    if ph == 0 and np.linalg.norm(p - wp) < 20: ph = 1; tgt = np.array(e.block.position)
                    u = tgt - p; nu = np.linalg.norm(u); a = v * u / nu if nu > 1e-6 else np.zeros(2)
                A.append(a.astype(np.float32)); e.step(a)
            meta.append((0, v, d))
        else:
            m = (0.3, 1.0)[(i - 16) % 2]; d = int(rng.integers(1, n + 1)); A = []
            for t in range(T): A.append((rng.uniform(-1, 1, 2) * m * (t < d * FS)).astype(np.float32))
            meta.append((1, m, d))
        out.append(np.stack(A))
    return np.stack(out), np.array(meta)


def collect(split, n, seeds, model):
    t0 = time.time(); res = []; dropped = {"warmup": 0, "ctx_mismatch": 0}
    for sd in seeds:
        w = warmup(sd)
        if w is None: dropped["warmup"] += 1; continue
        cand, meta = propose(sd, w, n)
        ctx = {}; agent_p = None
        for wn, kw in WORLDS.items():
            e = make_env(sd, kw); fr = [e.render()]
            for b in range(2): run_actions(e, w[b * FS:(b + 1) * FS]); fr.append(e.render())
            ctx[wn] = np.stack(fr)
        if any(np.abs(ctx[x].astype(int) - ctx["w0"].astype(int)).max() > 0 for x in ctx): dropped["ctx_mismatch"] += 1; continue
        ctx_emb = embed_frames(model, list(ctx["w0"]))
        P = {wn: np.zeros((K, n * FS, 3)) for wn in WORLDS}; fin = {wn: [] for wn in WORLDS}; bnd03 = []; agent_path = np.zeros((K, n * FS, 2)); p0 = None; b0 = None
        for k in range(K):
            for wn, kw in WORLDS.items():
                e = make_env(sd, kw); run_actions(e, w)
                if p0 is None and wn == "w0": p0 = np.array(e.agent.position); b0 = np.array(e.block.position)
                frs = []
                for t in range(n):
                    P[wn][k, t * FS:(t + 1) * FS] = run_actions(e, cand[k, t * FS:(t + 1) * FS], True)
                    if wn == "w03": frs.append(e.render())
                if wn == "w03": bnd03.append(frs)
                if wn != "w03": fin[wn].append(e.render())
                else: fin[wn].append(frs[-1])
            # agent path (world independent): replay in default
            e = make_env(sd, {}); run_actions(e, w)
            for t in range(n * FS): e.step(cand[k, t]); agent_path[k, t] = np.array(e.agent.position)
        fin_emb = {wn: embed_frames(model, fin[wn]) for wn in WORLDS}
        bnd_emb = embed_frames(model, [f for fr in bnd03 for f in fr]).reshape(K, n, 192)
        pix = {wn: np.stack(fin[wn]).astype(np.float32) / 255 for wn in WORLDS}
        def D(a, b): return (np.linalg.norm(P[a][..., :2] - P[b][..., :2], axis=-1) + 50 * np.abs(wrap(P[a][..., 2] - P[b][..., 2]))).mean(1)
        rec = dict(seed=sd, warm=w, cand=cand, meta=meta, ctx_emb=ctx_emb, bnd_emb03=bnd_emb, p0=p0, b0=b0, agent_path=agent_path,
                   D03=D("w0", "w03"), D005=D("w0", "w005"),
                   pix03=((pix["w0"] - pix["w03"]) ** 2).mean((1, 2, 3)), pix005=((pix["w0"] - pix["w005"]) ** 2).mean((1, 2, 3)),
                   lat03=((fin_emb["w0"] - fin_emb["w03"]) ** 2).mean(1), lat005=((fin_emb["w0"] - fin_emb["w005"]) ** 2).mean(1),
                   disp0=np.linalg.norm(P["w0"][:, :, :2] - b0, axis=-1).max(1), fin_emb03=fin_emb["w03"])
        res.append(rec)
    np.save(f"{WD}/{split}.npy", np.array(res, dtype=object), allow_pickle=True)
    ru = resource.getrusage(resource.RUSAGE_SELF)
    info = dict(split=split, n_model_steps=n, seeds_requested=len(seeds), seeds_kept=len(res), dropped=dropped, wall_s=round(time.time() - t0, 1), user_cpu_s=round(ru.ru_utime, 1), sys_cpu_s=round(ru.ru_stime, 1))
    json.dump(info, open(f"{WD}/{split}_collect_info.json", "w")); print(info)


# ------------------------------------------------------------------ scoring
def rollout(model, ctx, A_all, s):  # ctx (3,192) ; A_all (K, 2+n, 10)
    Kc, n = A_all.shape[0], A_all.shape[1] - 2
    with torch.no_grad():
        ae = model.action_encoder(torch.from_numpy(A_all).float() * s); embs = [torch.from_numpy(ctx[i]).float().expand(Kc, -1) for i in range(3)]
        for j in range(n):
            idx = 2 + j; p = model.predict(torch.stack(embs[-3:], 1), ae[:, idx - 2:idx + 1])[:, -1]; embs.append(p)
    return torch.stack(embs[3:], 1)  # (K, n, 192)


def blocks(warm, cand): return np.concatenate([np.broadcast_to(warm.reshape(2, 10), (cand.shape[0], 2, 10)), cand.reshape(cand.shape[0], -1, 10)], 1).astype(np.float32)


def model_scores(model, r, s):
    A = blocks(r["warm"], r["cand"]); n = A.shape[1] - 2
    pred = rollout(model, r["ctx_emb"], A, s); An = A.copy(); An[:, 2:] = 0; null = rollout(model, r["ctx_emb"], An, s)
    m1 = ((pred[:, -1] - null[:, -1]) ** 2).sum(-1).numpy()
    prev = torch.cat([torch.from_numpy(r["ctx_emb"][2]).float().expand(pred.shape[0], 1, -1), pred[:, :-1]], 1)
    m2 = ((pred - prev) ** 2).sum(-1).sum(-1).numpy()
    g = torch.Generator().manual_seed(int(r["seed"])); acc = 0
    for _ in range(4):
        Ap = A.copy(); Ap[:, 2:] = np.clip(Ap[:, 2:] + 0.1 * torch.randn(Ap[:, 2:].shape, generator=g).numpy(), -1, 1); acc = acc + ((rollout(model, r["ctx_emb"], Ap, s)[:, -1] - pred[:, -1]) ** 2).sum(-1).numpy()
    m3 = acc / 4
    # retrospective (executed in world 0.3): teacher-forced one-step error / copy-last error along the executed trajectory
    ae = model.action_encoder(torch.from_numpy(A).float() * s); e_pred = 0; e_cp = 0
    full = np.concatenate([np.broadcast_to(r["ctx_emb"][None], (A.shape[0], 3, 192)), r["bnd_emb03"]], 1)  # frames f0..f(2+n)
    full = torch.from_numpy(full).float()
    with torch.no_grad():
        for j in range(n):
            p = model.predict(full[:, j:j + 3], ae[:, j:j + 3])[:, -1]; e_pred = e_pred + ((p - full[:, j + 3]) ** 2).mean(-1); e_cp = e_cp + ((full[:, j + 2] - full[:, j + 3]) ** 2).mean(-1)
    R = (e_pred / (e_cp + 1e-8)).numpy()
    return dict(M1=m1, M2=m2, M3=m3, R=R)


def baseline_scores(r, coef, r0=60.0):
    cand = r["cand"]; path = r["p0"] + coef * 100 * np.cumsum(cand, axis=1); dist = np.linalg.norm(path - r["b0"], axis=-1).min(1)
    mag = np.linalg.norm(cand, axis=-1).sum(1); dur = (np.abs(cand).sum(-1).reshape(cand.shape[0], -1, FS).sum(-1) > 1e-9).sum(1).astype(float)
    return dict(B1=mag, B2=dur, B3=-dist, B4=(dist < r0) * mag, B0=np.zeros(len(mag)), PRIV_contact=(r["disp0"] > 1.0).astype(float), PRIV_disp=r["disp0"])


def p1(score, D):
    if D.max() - D.mean() < 1e-9: return np.nan
    top = np.flatnonzero(score >= score.max() - 1e-12); return (D[top].mean() - D.mean()) / (D.max() - D.mean())


def p2(score, D, contact):
    idx = np.flatnonzero(contact)
    if len(idx) < 4: return np.nan
    a, b = rankdata(score[idx]), rankdata(D[idx])
    if a.std() < 1e-12 or b.std() < 1e-12: return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def per_seed(recs, scorefn, ref="D03"):
    out = {}
    for r in recs:
        D = r[ref]; contact = r["disp0"] > 1.0
        sc = scorefn(r)
        for name, v in sc.items(): out.setdefault(name, []).append((p1(v, D), p2(v, D, contact)))
    return {k: np.array(v) for k, v in out.items()}


def boot(a, b, B=10000, seed=0):  # paired seed-level bootstrap of mean(a-b), ignoring NaN pairs
    ok = ~(np.isnan(a) | np.isnan(b)); d = (a - b)[ok]; rng = np.random.default_rng(seed); n = len(d)
    m = np.array([d[rng.integers(0, n, n)].mean() for _ in range(B)])
    return dict(n=int(n), mean=float(d.mean()), lo95_one_sided=float(np.percentile(m, 5)), ci95=[float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))])


def analyze(split, model, lock=None):
    recs = list(np.load(f"{WD}/{split}.npy", allow_pickle=True)); info = json.load(open(f"{WD}/{split}_collect_info.json"))
    coef = lock["path_coef"] if lock else None
    out = dict(collect_info=info, n_seeds=len(recs))
    for s in ((4.0,) if split == "pilot" else (4.0, 2.0, 6.0)):
        ms = [model_scores(model, r, s) for r in recs]
        def fn(r, ms=ms, recs=recs):
            i = recs.index(r) if False else r["_i"]; d = dict(ms[i]); d.update(baseline_scores(r, coef) if coef is not None else {}); return d
        for i, r in enumerate(recs): r["_i"] = i
        for ref in ("D03", "D005", "pix03", "lat03"):
            if s != 4.0 and ref != "D03": continue
            ps = per_seed(recs, fn, ref); out.setdefault(f"scale{s}", {})[ref] = {k: dict(P1=float(np.nanmean(v[:, 0])), P2=float(np.nanmean(v[:, 1])), n1=int((~np.isnan(v[:, 0])).sum()), n2=int((~np.isnan(v[:, 1])).sum())) for k, v in ps.items()}
            if s == 4.0 and ref == "D03": out["_per_seed"] = ps; out["_scores"] = [fn(r) for r in recs]
    return recs, out


def fit_coef(recs):
    X = np.concatenate([100 * np.cumsum(r["cand"], axis=1).reshape(-1, 2) for r in recs]); Y = np.concatenate([(r["agent_path"] - r["p0"]).reshape(-1, 2) for r in recs])
    return float((X * Y).sum() / (X * X).sum())


if __name__ == "__main__":
    if MODE == "collect":
        split = sys.argv[4]; model = load_model()
        if split == "pilot":
            n = int(sys.argv[5]); collect("pilot", n, list(range(3000, 3040)), model)
        else:
            lock = json.load(open(f"{HERE}/wm01a_locked.json")); collect("eval", lock["n_model_steps"], list(range(4000, 4200)), model)
    elif MODE == "lock":
        model = load_model(); recs = list(np.load(f"{WD}/pilot.npy", allow_pickle=True)); info = json.load(open(f"{WD}/pilot_collect_info.json"))
        coef = fit_coef(recs); contact = float(np.mean([(r["disp0"] > 1.0).mean() for r in recs]))
        _, out = analyze("pilot", model, dict(path_coef=coef)); ps = out.pop("_per_seed"); out.pop("_scores")
        base = {k: dict(P1=float(np.nanmean(v[:, 0])), P2=float(np.nanmean(v[:, 1]))) for k, v in ps.items()}
        det = {k: base[k] for k in ("B1", "B2", "B3", "B4")}
        lock = dict(n_model_steps=info["n_model_steps"], path_coef=coef, contact_fraction_pilot=contact, strongest_baseline_P1=max(det, key=lambda k: det[k]["P1"]),
                    strongest_baseline_P2=max(det, key=lambda k: det[k]["P2"]), pilot_baseline_values=det, pilot_collect_info=info,
                    note="selected on calibration seeds 3000-3039 only; model-signal definitions were fixed in the protocol before the pilot and not changed")
        json.dump(lock, open(f"{HERE}/wm01a_locked.json", "w"), indent=1); json.dump(out, open(f"{WD}/pilot_analysis.json", "w"), indent=1, default=float); print(json.dumps(lock, indent=1))
    elif MODE == "analyze":
        model = load_model(); lock = json.load(open(f"{HERE}/wm01a_locked.json")); recs, out = analyze("eval", model, lock)
        ps = out.pop("_per_seed"); scores = out.pop("_scores"); res = dict(out); sb1, sb2 = lock["strongest_baseline_P1"], lock["strongest_baseline_P2"]
        dec = {}
        dec["P1_M1_minus_strongest"] = dict(baseline=sb1, **boot(ps["M1"][:, 0], ps[sb1][:, 0])); dec["P2_M1_minus_strongest"] = dict(baseline=sb2, **boot(ps["M1"][:, 1], ps[sb2][:, 1]))
        for b in ("B1", "B2", "B3", "B4", "PRIV_contact", "PRIV_disp"):
            dec[f"P1_M1_minus_{b}"] = boot(ps["M1"][:, 0], ps[b][:, 0]); dec[f"P2_M1_minus_{b}"] = boot(ps["M1"][:, 1], ps[b][:, 1])
        for sig in ("M2", "M3", "R"):
            dec[f"P1_{sig}_minus_strongest"] = boot(ps[sig][:, 0], ps[sb1][:, 0]); dec[f"P2_{sig}_minus_strongest"] = boot(ps[sig][:, 1], ps[sb2][:, 1])
        rng = np.random.default_rng(7); sh1, sh2 = [], []
        for rep in range(1000):
            v1, v2 = [], []
            for r, sc in zip(recs, scores):
                pm = rng.permutation(sc["M1"]); v1.append(p1(pm, r["D03"])); v2.append(p2(pm, r["D03"], r["disp0"] > 1.0))
            sh1.append(np.nanmean(v1)); sh2.append(np.nanmean(v2))
        dec["shuffled_control"] = dict(P1_mean=float(np.mean(sh1)), P1_p95=float(np.percentile(sh1, 95)), P2_mean=float(np.mean(sh2)), P2_p95=float(np.percentile(sh2, 95)))
        m1_p1, m1_p2 = float(np.nanmean(ps["M1"][:, 0])), float(np.nanmean(ps["M1"][:, 1]))
        d1, d2 = dec["P1_M1_minus_strongest"], dec["P2_M1_minus_strongest"]; sc_ = dec["shuffled_control"]
        crit = dict(P1_point_ge_0p10=d1["mean"] >= 0.10, P1_lower_gt_0=d1["lo95_one_sided"] > 0, P1_above_shuffled_p95=m1_p1 > sc_["P1_p95"],
                    P2_point_ge_0p10=d2["mean"] >= 0.10, P2_lower_gt_0=d2["lo95_one_sided"] > 0, P2_above_shuffled_p95=m1_p2 > sc_["P2_p95"])
        dec["criteria"] = crit; dec["M1_meets_decision_rule"] = bool(all(crit.values()))
        # achieved informativeness in physical units (D03) for M1, strongest baseline, random, oracle
        def phys(name):
            sel = []; 
            for r, sc in zip(recs, scores):
                top = np.flatnonzero(sc[name] >= sc[name].max() - 1e-12); sel.append(r["D03"][top].mean())
            return float(np.mean(sel))
        dec["achieved_D03"] = dict(random=float(np.mean([r["D03"].mean() for r in recs])), M1=phys("M1"), strongest_P1=phys(sb1), PRIV_contact=phys("PRIV_contact"), PRIV_disp=phys("PRIV_disp"), oracle=float(np.mean([r["D03"].max() for r in recs])))
        dec["seed_counts"] = dict(P1_valid=int((~np.isnan(ps["M1"][:, 0])).sum()), P2_valid=int((~np.isnan(ps["M1"][:, 1])).sum()), evaluated=len(recs))
        res["decision"] = dec; res["lock"] = lock
        ru = resource.getrusage(resource.RUSAGE_SELF); res["analysis_cpu_s"] = round(ru.ru_utime + ru.ru_stime, 1)
        json.dump(res, open(f"{HERE}/wm01a_results.json", "w"), indent=1, default=float); print(json.dumps(dec, indent=1, default=float))
