"""Round 46 pre-registered retrieval. Usage: build_requests.py STAGEB_RESULTS MANIFEST_DIR FEATS.npz OUT_DIR
Builds, for each of the 96 Stage B episodes used as a QUERY (new start+goal), memory banks from episodes of OTHER source trajectories only, retrieves one stored action sequence per
(bank type, rule) and writes requests.json (all candidate sequences to execute) and retrieval.json (which candidate each rule chose). Uses only: frozen DINOv2 embeddings, agent proprioception,
stored actions and the stored success label. The simulator state is used only by the labelled ORACLE rule O_priv and, later, by evaluation."""
import sys, json, glob, numpy as np
R, MAN, FE, OUT = sys.argv[1:5]; K = 25
M = json.load(open(f"{MAN}/manifest.json"))["episodes"]; traj = np.array([m["traj_id"] for m in M]); F = np.load(FE)
ok = {}
for f in glob.glob(f"{R}/b?_summary.json"):
    for e in json.load(open(f))["episodes"]: ok[e["episode"]] = bool(e["success"])
succ = np.array([ok[k] for k in range(96)])
acts = [np.load(f"{R}/b{1 if k < 48 else 2}_ep{k:03d}.npz")["actions_executed"][0] for k in range(96)]
def phi(v, st): return np.concatenate([v, st[:, :2] / 512.0], 1)             # unit-norm visual embedding + agent-position proprioception / 512
Pi, Pg, Pf = phi(F["init"], F["init_state"]), phi(F["goal"], F["goal_state"]), phi(F["final"], F["final_state"])
def priv(s): return np.concatenate([s[:, :4] / 512.0, np.cos(s[:, 4:5]), np.sin(s[:, 4:5])], 1)   # ORACLE only
Si, Sg, Sf = priv(F["init_state"]), priv(F["goal_state"]), priv(F["final_state"])
d2 = lambda a, b: ((a - b) ** 2).sum(-1)
req, ret = {}, {}
for q in range(96):
    pool = np.where(traj != traj[q])[0]
    banks = {"S": pool[succ[pool]], "F": pool[~succ[pool]], "M": pool}
    cand, ret[str(q)] = set(), {}
    for bi, (bn, idx) in enumerate(banks.items()):
        bank = np.random.default_rng([46, q, bi]).choice(idx, K, replace=False)              # matched memory size K=25, fixed seed
        sc = {"R1_random": None,
              "R2_init_goal": d2(Pi[q], Pi[bank]) + d2(Pg[q], Pg[bank]),                      # init similarity + intended-goal similarity
              "R3_init_outcome": d2(Pi[q], Pi[bank]) + d2(Pg[q], Pf[bank]),                   # init similarity + achieved-outcome similarity
              "R4_init_only": d2(Pi[q], Pi[bank]),
              "O_priv_outcome": d2(Si[q], Si[bank]) + d2(Sg[q], Sf[bank])}                    # ORACLE: privileged simulator state
        ch = {r: int(bank[np.argmin(s)]) for r, s in sc.items() if s is not None}
        ch["R1_random"] = int(np.random.default_rng([46, q, bi, 99]).choice(bank))
        ret[str(q)][bn] = dict(bank=[int(b) for b in bank], choice=ch); cand |= set(int(b) for b in bank)
    req[str(q)] = [dict(id=f"c{m}", actions=acts[m].tolist()) for m in sorted(cand)]
json.dump(req, open(f"{OUT}/requests.json", "w")); json.dump(ret, open(f"{OUT}/retrieval.json", "w"))
print("queries", len(req), "mean candidates", np.mean([len(v) for v in req.values()]), "total rollouts", sum(len(v) for v in req.values()))
