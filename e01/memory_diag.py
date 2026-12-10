"""Round 23 diagnosis of the two failed mandatory pre-run criteria (no training; initial weights only)."""
import json
import numpy as np
import torch
from collections import defaultdict
from . import memory_symbolic as M
from . import inference as I

D = M.Data()
X = D.percept("main")
out = {}
# --- determination mismatches: which (script, factor, time) cells
pref, _ = I._prefix_suffix_keys(D.Str)
Rt, T = D.Str.R, D.T
lab3 = [D.layout, D.za, D.zb]
cells = defaultdict(int)
for t in range(T + 1):
    g = defaultdict(list)
    for r in range(Rt):
        g[pref[r][t]].append(r)
    for idx in g.values():
        for f in range(3):
            det = len({int(lab3[f][D.tr[i]]) for i in idx}) == 1
            for i in idx:
                if det != (t >= D.tdet[(D.script[D.tr[i]], f)]):
                    cells[(D.script[D.tr[i]], ("layout", "za", "zb")[f], t, det, len(idx))] += 1
out["determination_mismatches"] = [dict(script=k[0], factor=k[1], t=k[2], group_says_determined=k[3], group_size=k[4], configs=v) for k, v in sorted(cells.items())]
out["determination_mismatch_total"] = int(sum(cells.values()))
out["tdet_by_script"] = {s: [D.tdet[(s, f)] for f in range(3)] for s in sorted({D.script[i] for i in D.tr})}
# --- sensitivity at initialisation
torch.manual_seed(0)
m = M.Memory("main"); m.eval()
rows = torch.tensor(D.tr[:32])
with torch.no_grad():
    ms, cs, zs = m(X[rows], D.aprev[rows])
    perm = torch.roll(torch.arange(32), 7)
    ms2, cs2, zs2 = m(X[rows][perm], D.aprev[rows])
    per_t = [float((zs[:, t] - zs2[:, t]).abs().mean()) for t in range(T + 1)]
    out["final_percept_distinct_rows_over_all_train_configs"] = int(len({X[i, T].numpy().tobytes() for i in D.tr}))
    out["final_percept_distinct_in_batch"] = int(len({X[i, T].numpy().tobytes() for i in rows.tolist()}))
    out["mean_abs_dz_pre_quantisation_per_step_after_percept_swap"] = per_t
    out["distinct_codes_per_step_in_batch"] = [int(len({tuple(c) for c in cs[:, t].tolist()})) for t in range(T + 1)]
    # per-step sensitivity of z_t to x_t with the previous code held fixed (isolates the percept pathway from the quantised recurrence)
    sens = []
    for t in range(T + 1):
        mp = ms[:, t - 1] if t else torch.zeros(32, M.D_M)
        a = m.step(mp, X[rows][:, t], D.aprev[rows][:, t], t)[2]
        b = m.step(mp, X[rows][perm][:, t], D.aprev[rows][:, t], t)[2]
        sens.append(float((a - b).abs().mean()))
    out["mean_abs_dz_one_step_percept_swap_code_fixed"] = sens
    out["distinct_percepts_per_step_in_batch"] = [int(len({X[i, t].numpy().tobytes() for i in rows.tolist()})) for t in range(T + 1)]
    out["preact_std_final_step"] = float(zs[:, T].std())
json.dump(out, open("research/experiments/E01/m2/memory/memory_preflight_diagnosis.json", "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k not in ("determination_mismatches",)})[:2500])
print(out["determination_mismatches"][:8])
