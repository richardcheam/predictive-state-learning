"""Round 46 analysis. Usage: analyze_reuse.py TRANSFER_SUMMARY.json RETRIEVAL.json MANIFEST_DIR STAGEB_ANALYSIS.json OUT.json"""
import sys, json, numpy as np
TS, RT, MAN, SB, OUT = sys.argv[1:6]
E = {e["episode"]: e for e in json.load(open(TS))["episodes"]}; RET = json.load(open(RT)); M = json.load(open(f"{MAN}/manifest.json"))["episodes"]
traj = np.array([m["traj_id"] for m in M]); n = 96; assert len(E) == n
def wilson(s, n, z=1.96):
    p = s / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)); return [float((c - h) / d), float((c + h) / d)]
U = np.unique(traj); IDX = [np.where(traj == t)[0] for t in U]
def cboot(x, B=20000, seed=0):
    rng = np.random.default_rng(seed); v = np.empty(B)
    for b in range(B):
        ch = rng.integers(0, len(U), len(U)); v[b] = np.concatenate([x[IDX[c]] for c in ch]).mean()
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
def start_err(q):  # error of the start configuration (no action) against the goal
    g = np.array(M[q]["goal_state"]); s = np.array(M[q]["init_state"]); a = abs(g[4] - s[4]); a = min(a, 2 * np.pi - a)
    return dict(agent=np.linalg.norm(g[:2] - s[:2]), block=np.linalg.norm(g[2:4] - s[2:4]), angle=a)
SE = [start_err(q) for q in range(n)]
rules = ["R1_random", "R2_init_goal", "R3_init_outcome", "R4_init_only", "O_priv_outcome", "O_best"]
def get(q, bank, rule):
    r = E[q]["transfer"]
    if rule == "O_best":   # hindsight best of the bank by (success, then lowest 4d error)
        c = [r[f"c{m}"] for m in RET[str(q)][bank]["bank"]]; return min(c, key=lambda x: (not x["success"], x["pos_err_4d"]))
    return r[f"c{RET[str(q)][bank]['choice'][rule]}"]
res = {}; per = {}
for b in "SFM":
    for rule in rules:
        rows = [get(q, b, rule) for q in range(n)]; s = np.array([r["success"] for r in rows], float)
        ag = np.array([r["agent_pos_err"] for r in rows]); bl = np.array([r["block_pos_err"] for r in rows]); an = np.array([r["block_angle_err"] for r in rows])
        sa = np.array([x["agent"] for x in SE]); sb = np.array([x["block"] for x in SE]); sn = np.array([x["angle"] for x in SE])
        res[f"{b}/{rule}"] = dict(successes=int(s.sum()), rate=float(s.mean()), wilson=wilson(int(s.sum()), n), cluster_ci=cboot(s),
            agent_err_median=float(np.median(ag)), block_err_median=float(np.median(bl)), angle_err_median=float(np.median(an)),
            block_err_mean=float(bl.mean()), agent_err_mean=float(ag.mean()),
            start_block_err_median=float(np.median(sb)), start_agent_err_median=float(np.median(sa)),
            block_improved=float((bl < sb).mean()), agent_improved=float((ag < sa).mean()), angle_improved=float((an < sn).mean()),
            all_three_improved=float(((bl < sb) & (ag < sa) & (an < sn)).mean()), block_within_20=float((bl < 20).mean()), angle_ok=float((an < np.pi / 9).mean()))
        per[f"{b}/{rule}"] = dict(s=s, bl=bl, ag=ag)
# paired differences versus random retrieval within the same bank (cluster bootstrap)
def pdiff(x, y, B=20000, seed=1):
    d = x - y; rng = np.random.default_rng(seed); v = np.array([np.concatenate([d[IDX[c]] for c in rng.integers(0, len(U), len(U))]).mean() for _ in range(B)]); return [float(d.mean()), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
paired = {}
for b in "SFM":
    for rule in ("R2_init_goal", "R3_init_outcome", "R4_init_only"):
        paired[f"{b}/{rule}-R1_random"] = dict(success=pdiff(per[f"{b}/{rule}"]["s"], per[f"{b}/R1_random"]["s"]), block_err=pdiff(per[f"{b}/{rule}"]["bl"], per[f"{b}/R1_random"]["bl"]))
    paired[f"{b}/R3-R2"] = dict(success=pdiff(per[f"{b}/R3_init_outcome"]["s"], per[f"{b}/R2_init_goal"]["s"]), block_err=pdiff(per[f"{b}/R3_init_outcome"]["bl"], per[f"{b}/R2_init_goal"]["bl"]))
# retrieval diagnostics (non-oracle rules): what the retrieved memory itself was
ck = {}
for b in "SFM":
    for rule in ("R2_init_goal", "R3_init_outcome", "R4_init_only"):
        ch = [RET[str(q)][b]["choice"][rule] for q in range(n)]; ck[f"{b}/{rule}"] = dict(distinct_memories_used=len(set(ch)), max_reuse=int(max(np.bincount(ch))))
out = dict(n_queries=n, bank_size=25, results=res, paired_vs_random=paired, retrieval_diagnostics=ck)
# any-candidate coverage: how many queries have at least one successful sequence anywhere in their candidate union (oracle)
out["oracle_any_success_in_union"] = int(sum(any(v["success"] for v in E[q]["transfer"].values()) for q in range(n)))
json.dump(out, open(OUT, "w"), indent=1)
for k, v in res.items(): print(f"{k:22s} succ {v['successes']:3d}/96 [{v['cluster_ci'][0]:.2f},{v['cluster_ci'][1]:.2f}]  med err agent {v['agent_err_median']:.0f} block {v['block_err_median']:.0f} ang {v['angle_err_median']:.2f} | start agent {v['start_agent_err_median']:.0f} block {v['start_block_err_median']:.0f} | blk<20 {v['block_within_20']:.2f} improved blk {v['block_improved']:.2f} ag {v['agent_improved']:.2f} all3 {v['all_three_improved']:.2f}")
print(json.dumps(paired, indent=0)[:2500]); print(ck, out["oracle_any_success_in_union"])
