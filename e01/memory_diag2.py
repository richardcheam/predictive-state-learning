"""Round 24 diagnosis of the failed main model (saved weights only; no training)."""
import json, math
import numpy as np, torch
from collections import Counter
from . import memory_symbolic as M

D = M.Data()
out = {}
for mode in ("main", "blind"):
    m = M.Memory(mode); m.load_state_dict(torch.load(f"checkpoints_stage1/memory_{mode}.pt")); m.eval()
    res = {}
    for split, rows in (("train", D.tr), ("val", D.va)):
        with torch.no_grad():
            ms, cs, zs = M.forward_rows(m, D, rows, mode)
        T = D.T
        fin = [tuple(c) for c in cs[:, T].tolist()]
        lab = [(int(D.layout[r]), int(D.za[r]) if D.revealed[r] else -1, int(D.zb[r]) if D.revealed[r] else -1) for r in rows]
        def H(xs):
            c = Counter(xs); n = len(xs); return -sum(v / n * math.log2(v / n) for v in c.values())
        mi = H(fin) + H(lab) - H(list(zip(fin, lab)))
        res[split] = dict(rows=len(rows), distinct_final_codes=len(set(fin)), terminal_label_classes=len(set(lab)), final_code_entropy_bits=H(fin), terminal_label_entropy_bits=H(lab),
                          mutual_information_final_code_vs_terminal_label_bits=mi,
                          distinct_codes_per_step=[len({tuple(c) for c in cs[:, t].tolist()}) for t in range(T + 1)],
                          level_usage_per_dim=[Counter(cs[:, :, d].flatten().tolist()) for d in range(m.d)],
                          fraction_preact_saturated=float((torch.tanh(zs).abs() > 0.99).float().mean()))
        res[split]["level_usage_per_dim"] = [{int(k): v for k, v in c.items()} for c in res[split]["level_usage_per_dim"]]
        # factor information in the final code (empirical mutual information with each factor on revealed rows)
        rv = D.revealed[np.array(rows)]
        for nm, arr in (("za", D.za), ("zb", D.zb), ("layout", D.layout)):
            sel = [i for i in range(len(rows)) if (rv[i] or nm == "layout")]
            res[split][f"MI_final_code_{nm}_bits"] = H([fin[i] for i in sel]) + H([int(arr[rows[i]]) for i in sel]) - H([(fin[i], int(arr[rows[i]])) for i in sel])
            res[split][f"entropy_{nm}_bits"] = H([int(arr[rows[i]]) for i in sel])
    out[mode] = res
json.dump(out, open("research/experiments/E01/m2/memory/memory_main_diagnosis.json", "w"), indent=1)
for mode in out:
    for split in out[mode]:
        r = out[mode][split]
        print(mode, split, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k in ("distinct_final_codes", "terminal_label_classes", "final_code_entropy_bits", "terminal_label_entropy_bits", "mutual_information_final_code_vs_terminal_label_bits", "fraction_preact_saturated", "MI_final_code_za_bits", "entropy_za_bits", "MI_final_code_zb_bits", "MI_final_code_layout_bits", "entropy_layout_bits")})
        print('  levels', r["level_usage_per_dim"])
