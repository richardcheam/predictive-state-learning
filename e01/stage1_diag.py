"""Stage 1 failure diagnosis from the saved checkpoints (no training; one gradient evaluation per model)."""
from __future__ import annotations

import json
import math
import sys

import numpy as np
import torch
import torch.nn.functional as Fn

from . import distractors as D
from . import stage1 as S1


def main(out="research/experiments/E01/m2/stage1"):
    S, base, lab, units = S1.build_dev_cached()
    rgb = S1.render_all(base)
    dev = torch.device("cpu")
    from . import split as SP
    va_idx = [i for i, u in enumerate(units) if SP.split_of(u) == "val"]
    tr_idx = [i for i, u in enumerate(units) if SP.split_of(u) == "train"]
    T = S.T
    tl = torch.from_numpy(S1.tiles()).float() / 255.0
    sym = torch.from_numpy(np.array([[D.symbol(S1.LIB, s, t) for t in range(T + 1 + S1.HOR)] for s in S1.DST]))

    class V:  # minimal split view (no oracles needed here)
        pass
    res = {}
    for kind, d, L in (("B11", 4, 4), ("B10", 5, 4)):
        net = S1.B11Net(d, L, 48) if kind == "B11" else S1.B10Net(d, L)
        net.load_state_dict(torch.load(f"checkpoints_stage1/{kind}_s0.pt", map_location="cpu"))
        net.eval()
        sp = V()
        sp.rgb = torch.from_numpy(rgb[va_idx])
        ap = torch.full((len(va_idx), T + 1), S1.NACT, dtype=torch.long)
        ap[:, 1:] = torch.from_numpy(S.actions[va_idx])
        sp.aprev = ap
        r = {}
        zs, us, cs, es = [], [], [], []
        with torch.no_grad():
            for ds_i in range(len(S1.DST)):
                idx = torch.arange(len(va_idx))
                ds = torch.full((len(idx),), ds_i)
                f = S1.frames_of(sp, idx, ds, tl, sym)
                e = net.core.enc.embed(f.flatten(0, 1)).view(len(idx), T + 1, -1)
                h = torch.zeros(len(idx), d)
                zt, ut, ct = [], [], []
                for t in range(T + 1):
                    z = net.core.cell(torch.cat([e[:, t], Fn.one_hot(sp.aprev[:, t], S1.NACT + 1).float()], 1), h)
                    u = (torch.tanh(z) + 1) / 2 * (L - 1)
                    h, c = net.core.quant(z)
                    zt.append(z); ut.append(u); ct.append(c)
                zs.append(torch.stack(zt, 1)); us.append(torch.stack(ut, 1)); cs.append(torch.stack(ct, 1)); es.append(e)
        z, u, c, e = (torch.cat(x) for x in (zs, us, cs, es))                  # (N, T+1, ...)
        r["pre_activation_z_final"] = dict(min=[float(x) for x in z[:, -1].min(0).values], max=[float(x) for x in z[:, -1].max(0).values],
                                           std=[float(x) for x in z[:, -1].std(0)])
        r["u_final_min_max"] = dict(min=[round(float(x), 3) for x in u[:, -1].min(0).values], max=[round(float(x), 3) for x in u[:, -1].max(0).values])
        r["distinct_codes_per_time"] = [len({tuple(x.tolist()) for x in c[:, t]}) for t in range(T + 1)]
        r["code_values_seen_per_dim"] = [sorted({int(v) for v in c[:, :, j].flatten()}) for j in range(d)]
        r["u_distance_to_nearest_bin_boundary_final"] = [round(float((u[:, -1, j] - u[:, -1, j].floor() - 0.5).abs().min()), 4) for j in range(d)]
        # is information present before the recurrent core? separation of frames that show a key from frames that do not
        key_frame = np.array([[(base[i, t][3, 6, 0] == S1.KEY_T) or (base[i, t][3, 5, 0] == S1.KEY_T) for t in range(T + 1)] for i in va_idx])
        ee = e[:len(va_idx)].numpy()                                            # ds = 0 rows
        kf = ee[key_frame]; nk = ee[~key_frame]
        r["embedding_key_frames"] = dict(n_key=int(key_frame.sum()), mean_embedding_distance=float(np.linalg.norm(kf.mean(0) - nk.mean(0))),
                                         within_std=float(np.sqrt((nk.var(0)).sum())) if len(nk) else None)
        # gradient evaluation: one training batch
        net.train()
        idx = torch.arange(32)
        ds = torch.zeros(32, dtype=torch.long)
        trs = V()
        trs.rgb = torch.from_numpy(rgb[tr_idx[:200]])
        ap2 = torch.full((200, T + 1), S1.NACT, dtype=torch.long); ap2[:, 1:] = torch.from_numpy(S.actions[tr_idx[:200]])
        trs.aprev = ap2
        h, codes, _ = net.core(S1.frames_of(trs, idx, ds, tl, sym), trs.aprev[idx])
        if kind == "B11":
            loss = Fn.cross_entropy(net.head(h), torch.zeros(32, dtype=torch.long))
        else:
            cand = torch.randint(0, 7, (32, 4, S1.HOR))
            loss = net.head(h, cand).pow(2).mean()
        loss.backward()
        gn = lambda m: float(math.sqrt(sum(float(p.grad.pow(2).sum()) for p in m.parameters() if p.grad is not None)))
        r["gradient_norm_one_batch"] = dict(encoder=gn(net.core.enc), recurrent_cell=gn(net.core.cell))
        res[kind] = r
    json.dump(res, open(f"{out}/stage1_diagnosis.json", "w"), indent=1)
    print(json.dumps(res, indent=1)[:3500])


if __name__ == "__main__":
    main()
