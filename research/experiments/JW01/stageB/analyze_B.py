"""JW01 Stage B analysis. Usage: python analyze_B.py RESULTS_DIR (contains b1_*, b2_* summaries/npz) MANIFEST_DIR CONTROLS_JSON OUT_JSON"""
import sys, json, glob, numpy as np
RES, MAN, CTL, OUT = sys.argv[1:5]
man = json.load(open(f"{MAN}/manifest.json"))["episodes"]; ctl = {e["episode"]: e["controls"] for e in json.load(open(CTL))["episodes"]}
eps = {}
for f in sorted(glob.glob(f"{RES}/b?_summary.json")):
    for e in json.load(open(f))["episodes"]: eps[e["episode"]] = e
ks = sorted(eps); n = len(ks); print("episodes completed:", n)
succ = np.array([eps[k]["success"] for k in ks], float); traj = np.array([man[k]["traj_id"] for k in ks])
def wilson(s, n, z=1.96):
    p = s / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)); return ((c - h) / d, (c + h) / d)
def cluster_boot(x, g, B=20000, seed=0):
    rng = np.random.default_rng(seed); u = np.unique(g); idx = {t: np.where(g == t)[0] for t in u}; v = []
    for _ in range(B):
        ch = rng.choice(u, len(u)); v.append(np.mean(np.concatenate([x[idx[t]] for t in ch])))
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))
R = dict(n=n, successes=int(succ.sum()), rate=float(succ.mean()), wilson95=wilson(succ.sum(), n), cluster_bootstrap95_by_source_trajectory=cluster_boot(succ, traj), n_source_trajectories=int(len(np.unique(traj))),
         published_reference="JEPA-WM Push-T 70.2 (std 2.8 over seeds, paper Table 2); not a confidence interval of the same kind")
# ICC-style design effect
if len(np.unique(traj)) > 1:
    gm = {t: succ[traj == t].mean() for t in np.unique(traj)}; R["per_trajectory_success"] = {int(t): [float(gm[t]), int((traj == t).sum())] for t in gm}
for key in ("agent_pos_err", "block_pos_err", "block_angle_err", "pos_err_4d"):
    v = np.array([eps[k][key] for k in ks]); R[key] = dict(mean=float(v.mean()), median=float(np.median(v)), p25=float(np.percentile(v, 25)), p75=float(np.percentile(v, 75)))
R["unroll_seconds"] = dict(mean=float(np.mean([eps[k]["unroll_seconds"] for k in ks])), median=float(np.median([eps[k]["unroll_seconds"] for k in ks])), max=float(np.max([eps[k]["unroll_seconds"] for k in ks])))
R["peak_gpu_gb_max"] = float(np.max([eps[k]["peak_gpu_gb"] for k in ks]))
# latent objective
c0 = np.array([eps[k]["best_per_iter_cost"][0][0] for k in ks]); cb = np.array([np.min(eps[k]["best_per_iter_cost"][0]) for k in ks]); R["latent_cost"] = dict(first_iter_best_mean=float(c0.mean()), final_best_mean=float(cb.mean()), improved_in=int((cb < c0).sum()), n=n)
def auc(score, y):  # P(score of success < score of failure): lower cost -> success
    s1, s0 = score[y == 1], score[y == 0]
    return float(np.mean([(a < b) + 0.5 * (a == b) for a in s1 for b in s0])) if len(s1) and len(s0) else None
R["cost_vs_success"] = dict(auc_final_best_cost_lower_for_success=auc(cb, succ), auc_cost_reduction_higher_for_success=(auc(-(c0 - cb), succ)), mean_final_cost_success=float(cb[succ == 1].mean()) if succ.sum() else None, mean_final_cost_failure=float(cb[succ == 0].mean()) if (succ == 0).sum() else None)
fin = np.array([np.load(f"{RES}/{'b1' if k <= 47 else 'b2'}_ep{k:03d}.npz")["latent_dist_to_goal_visual"][-1] for k in ks]) if True else None
R["cost_vs_success"]["auc_final_observed_latent_distance_lower_for_success"] = auc(fin, succ)
# controls on the same episodes
R["controls"] = {c: dict(successes=int(sum(ctl[k][c]["success"] for k in ks)), n=n) for c in ("initial", "zero", "random", "replay_recorded_actions")}
for c in ("initial", "zero", "random"):
    for key in ("agent_pos_err", "block_pos_err", "block_angle_err"): R["controls"][c][key + "_mean"] = float(np.mean([ctl[k][c][key] for k in ks]))
R["stageA_pairs_in_manifest"] = dict(episode0=[man[0]["traj_id"], man[0]["offset"]], episode1=[man[1]["traj_id"], man[1]["offset"]], note="episodes 0 and 1 reproduce the Stage A pairs (trajectory 7 offset 47; trajectory 18 offset 48) by construction of the upstream sequential sampler; Stage A outcomes are reported separately")
json.dump(R, open(OUT, "w"), indent=1, default=float); print(json.dumps(R, indent=1, default=float)[:3500])
