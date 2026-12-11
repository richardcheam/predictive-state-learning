"""Determinism check: (1) same seed+mode twice; (2) branch continuation (alt 6 = original expert actions) vs fresh expert run."""
import sys, numpy as np, json; sys.path.insert(0, __file__.rsplit('/', 1)[0])
import oc01_collect as oc
D = sys.argv[1]; out = {}
for t, tn in (("A", "drawer-open-v3"), ("B", "pick-place-v3"), ("C", "compo-draweropen-pickplace")):
    d = np.load(f"{D}/{t}_branch.npz"); seeds = sorted(set(d["seed"].tolist()))[:3]; res = []
    for sd in seeds:
        m = (d["seed"] == sd) & (d["alt"] == 6); t0 = int(d["t0"][m][0]); P = d["priv"][m][0]
        r1 = oc.run(tn, sd, "expert"); r2 = oc.run(tn, sd, "expert")
        same = bool(np.array_equal(r1["priv"], r2["priv"]) and np.array_equal(r1["img"], r2["img"]))
        T = len(P); cont = np.nanmax(np.abs(r1["priv"][t0:t0 + T] - P)) if len(r1["priv"]) >= t0 + T else None
        res.append(dict(seed=sd, rerun_identical=same, branch_vs_fresh_max_abs_priv_diff=None if cont is None else float(cont)))
    out[t] = res
print(json.dumps(out, indent=1))
