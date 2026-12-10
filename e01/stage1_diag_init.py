"""Stage 1 diagnosis, part 2: the same measurements at initialisation (seed 0), to separate 'saturated from the start' from
'collapsed during training'. No training."""
import json
import numpy as np
import torch
import torch.nn.functional as Fn
from . import distractors as D, split as SP, stage1 as S1


def main(out="research/experiments/E01/m2/stage1"):
    S, base, lab, units = S1.build_dev_cached()
    rgb = S1.render_all(base)
    va = [i for i, u in enumerate(units) if SP.split_of(u) == "val"]
    T = S.T
    tl = torch.from_numpy(S1.tiles()).float() / 255.0
    sym = torch.from_numpy(np.array([[D.symbol(S1.LIB, s, t) for t in range(T + 1 + S1.HOR)] for s in S1.DST]))

    class V: pass
    sp = V(); sp.rgb = torch.from_numpy(rgb[va]); ap = torch.full((len(va), T + 1), S1.NACT, dtype=torch.long); ap[:, 1:] = torch.from_numpy(S.actions[va]); sp.aprev = ap
    res = {}
    for kind, d, L in (("B11", 4, 4), ("B10", 5, 4)):
        torch.manual_seed(0)
        net = S1.B11Net(d, L, 48) if kind == "B11" else S1.B10Net(d, L)
        with torch.no_grad():
            idx = torch.arange(len(va)); ds = torch.zeros(len(va), dtype=torch.long)
            f = S1.frames_of(sp, idx, ds, tl, sym)
            e = net.core.enc.embed(f.flatten(0, 1)).view(len(va), T + 1, -1)
            h = torch.zeros(len(va), d); zs = []; cs = []
            for t in range(T + 1):
                z = net.core.cell(torch.cat([e[:, t], Fn.one_hot(sp.aprev[:, t], S1.NACT + 1).float()], 1), h)
                h, c = net.core.quant(z); zs.append(z); cs.append(c)
            z = torch.stack(zs, 1); c = torch.stack(cs, 1)
        res[kind] = dict(embedding_abs_mean=float(e.abs().mean()), embedding_abs_max=float(e.abs().max()),
                         z_abs_mean=float(z.abs().mean()), z_std_across_rows_final=[float(x) for x in z[:, -1].std(0)],
                         distinct_final_codes_at_init=len({tuple(x.tolist()) for x in c[:, -1]}),
                         distinct_codes_over_time_and_rows_at_init=len({tuple(x.tolist()) for x in c.reshape(-1, d)}))
    json.dump(res, open(f"{out}/stage1_diagnosis_init.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
