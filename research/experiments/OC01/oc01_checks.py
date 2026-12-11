"""OC01 Round 33 data checks (numpy only). Privileged state is used here for DATA AUDIT only."""
import numpy as np, glob, json, sys, os
D = sys.argv[1]
def eps(f):
    d = np.load(f); L = d["lengths"]; out = []; i = j = 0
    for l in L:
        out.append((d["priv"][i:i+l+1], d["action"][j:j+l], d["proprio"][i:i+l+1])); i += l + 1; j += l
    return out
res = {}
tot_frames = 0; tot_bytes = 0
for f in sorted(glob.glob(D + "/*.npz")):
    n = os.path.basename(f)[:-4]; tot_bytes += os.path.getsize(f)
    if "branch" in n: continue
    d = np.load(f); res[n] = dict(episodes=int(len(d["lengths"])), frames=int(d["lengths"].sum()), success=float(d["success_any"].mean())); tot_frames += int(d["lengths"].sum())
res["_total"] = dict(transition_frames=tot_frames, bytes=tot_bytes)
def regime(task_files, name):
    cnt = dict(n=0, drawer_moves=0, block_moves=0, hand_near_block=0, hand_near_handle=0, both_move=0, block_near_drawer=0, drawer_open_phase=0, block_moves_after_open=0)
    for f in task_files:
        for P, A, _ in eps(f):
            drw0 = P[0, 7:10]; opened = np.linalg.norm(P[:, 7:10] - drw0, axis=1) > 0.08
            s, nx = P[:-1], P[1:]
            dm = np.linalg.norm(nx[:, 7:10] - s[:, 7:10], axis=1) > 1e-3 if not np.isnan(P[0, 7]) else np.zeros(len(s), bool)
            bm = np.linalg.norm(nx[:, 4:7] - s[:, 4:7], axis=1) > 1e-3 if not np.isnan(P[0, 4]) else np.zeros(len(s), bool)
            nb = np.linalg.norm(s[:, :3] - s[:, 4:7], axis=1) < 0.06 if not np.isnan(P[0, 4]) else np.zeros(len(s), bool)
            nh = np.linalg.norm(s[:, :3] - (s[:, 7:10] + np.array([0, -0.16, 0])), axis=1) < 0.06 if not np.isnan(P[0, 7]) else np.zeros(len(s), bool)
            bd = (np.linalg.norm(s[:, 4:6] - s[:, 7:9], axis=1) < 0.12) if (not np.isnan(P[0, 4]) and not np.isnan(P[0, 7])) else np.zeros(len(s), bool)
            cnt["n"] += len(s); cnt["drawer_moves"] += int(dm.sum()); cnt["block_moves"] += int(bm.sum()); cnt["hand_near_block"] += int(nb.sum())
            cnt["hand_near_handle"] += int(nh.sum()); cnt["both_move"] += int((dm & bm).sum()); cnt["block_near_drawer"] += int(bd.sum())
            cnt["drawer_open_phase"] += int(opened[:-1].sum()); cnt["block_moves_after_open"] += int((bm & opened[:-1]).sum())
    res["regime_" + name] = {k: (v if k == "n" else round(v / cnt["n"], 3)) for k, v in cnt.items()}
for n in ("A_train", "B_train", "C_test_expert", "C_test_noisy", "C_fewshot"):
    regime(sorted(glob.glob(f"{D}/{n}_*.npz")), n)
# initial layout ranges
def inits(pat, sl):
    return np.array([P[0, sl] for f in sorted(glob.glob(D + pat)) for P, _, _ in eps(f)])
b0 = inits("/B_train_*.npz", slice(4, 7)); c0 = inits("/C_test_*.npz", slice(4, 7)); a0 = inits("/A_train_*.npz", slice(7, 10)); cd = inits("/C_test_*.npz", slice(7, 10))
res["init_ranges"] = dict(block_B_xy=[b0[:, :2].min(0).round(2).tolist(), b0[:, :2].max(0).round(2).tolist()], block_C_xy=[c0[:, :2].min(0).round(2).tolist(), c0[:, :2].max(0).round(2).tolist()],
    drawer_A_xyz=[a0.min(0).round(2).tolist(), a0.max(0).round(2).tolist()], drawer_C_xyz=[cd.min(0).round(2).tolist(), cd.max(0).round(2).tolist()])
# action coverage conditional on comparable states (nearest-neighbour in hand+block state, same task, hand_near_block regime)
def cond_cov(files, name, k=10):
    S = []; Aa = []
    for f in files:
        for P, A, _ in eps(f):
            S.append(np.nan_to_num(P[:-1, :7])); Aa.append(A)
    S = np.concatenate(S); Aa = np.concatenate(Aa); rng = np.random.default_rng(0); sel = rng.choice(len(S), min(400, len(S)), replace=False); out = []
    for i in sel:
        d = np.linalg.norm(S - S[i], axis=1); nn = np.argsort(d)[1:k + 1]; out.append(Aa[nn, :3].std(0).mean())
    res["cond_action_std_" + name] = round(float(np.mean(out)), 3)
for task in ("A", "B"):
    for m in ("expert", "noisy", "random"):
        fs = sorted(glob.glob(f"{D}/{task}_train_{m}_*.npz"))
        if fs: cond_cov(fs, f"{task}_{m}")
# branch audit
for t in ("A", "B", "C"):
    d = np.load(f"{D}/{t}_branch.npz"); P = d["priv"]; s = d["seed"]; a = d["alt"]; keys = sorted(set(zip(s.tolist(), d["t0"].tolist())))
    rows = []
    for sd, t0 in keys:
        m = (s == sd) & (d["t0"] == t0); Q = P[m]; end = Q[:, -1]; start = Q[0, 0]
        contact = (not np.isnan(start[4]) and np.linalg.norm(start[:3] - start[4:7]) < 0.06) or (not np.isnan(start[7]) and np.linalg.norm(start[:3] - (start[7:10] + np.array([0, -0.16, 0]))) < 0.06)
        obj = np.nan_to_num(end[:, 4:10]) ; spread = obj.std(0).mean(); hand_spread = end[:, :3].std(0).mean()
        rows.append((bool(contact), float(spread), float(hand_spread)))
    c = np.array([r[0] for r in rows]); sp = np.array([r[1] for r in rows]); hs = np.array([r[2] for r in rows])
    res["branch_" + t] = dict(groups=len(rows), contact_groups=int(c.sum()), obj_endpoint_spread_contact=round(float(sp[c].mean()), 4) if c.any() else None,
        obj_endpoint_spread_free=round(float(sp[~c].mean()), 4) if (~c).any() else None, hand_endpoint_spread=round(float(hs.mean()), 4))
print(json.dumps(res, indent=1))
