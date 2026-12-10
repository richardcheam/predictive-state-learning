"""Round 25: exact/bounded terminal-memory analysis of prediction versus decision under a fixed budget (CPU only, no training).

Population: the 880 training-support configurations of the finite-state instrument. Terminal relaxation: a code is a function of the
full history, so a budget of B bits is a partition of the history classes into at most 2^B cells. This is NOT sequentially realisable
memory in general; the time-indexed machine size of selected partitions is computed separately with the M1 machinery.
Prediction loss: the world part of the B10 loss (carry, front key, front floor; each normalised by ln of its class count, divided by 4
as in the four-component average); the distractor is excluded (resolved by the current frame). Decision value: the mean over the six
observation-measurable objectives of the best single decision per cell, from realised simulator utilities.
"""
from __future__ import annotations

import itertools
import json
import math
import os
import time
from collections import defaultdict

import numpy as np

from . import inference as I
from . import memory_symbolic as M
from . import stage1 as S1

OUT = "research/experiments/E01/m2/budget_frontier"
NK = S1.NK[:3]


class Pop:
    def __init__(self):
        D = M.Data()
        self.D = D
        tr = D.tr
        self.tr = tr
        self.Str = I.subset_configs(D.S, tr)
        self.R = len(tr)
        self.lab = D.lab[tr].astype(np.int64)                     # (R, K, H, 3)
        self.U = D.U[:, tr, :].astype(np.int64)                   # (G, R, K)
        self.G, self.K = self.U.shape[0], self.U.shape[2]
        self.H = self.lab.shape[2]
        hk = I.hist_keys(self.Str)
        gh = I.groups(hk)
        self.hist_groups = list(gh.values())
        # per-config factors known from the history
        c = self.Str.configs
        self.f = dict(layout=np.array([D.layout[i] for i in tr]), za=np.where(D.revealed[tr], D.za[tr], 4), zb=np.where(D.revealed[tr], D.zb[tr], 4),
                      zq=np.array([0 if x[3] == "red" else 1 for x in c]), zt=np.array([0 if x[4] == "red" else 1 for x in c]))
        self.tile_determined_by_history = bool(all(len({(self.f["zq"][i], self.f["zt"][i]) for i in g}) == 1 for g in self.hist_groups))
        # predictive classes: histories with identical conditional distributions over every (candidate, step, target)
        W = [np.stack([(self.lab[..., q] == c_).astype(np.int64) for c_ in range(NK[q])] + [np.zeros_like(self.lab[..., q])] * (5 - NK[q]), -1) for q in range(3)]
        self.onehot = np.stack(W, 3)                              # (R, K, H, 3, 5)
        sig = {}
        for gi, g in enumerate(self.hist_groups):
            cnt = self.onehot[g].sum(0)
            key = np.round(cnt / len(g), 9).tobytes()
            sig.setdefault(key, []).append(gi)
        self.classes = [sum((self.hist_groups[gi] for gi in v), []) for v in sig.values()]
        self.item_counts = np.stack([self.onehot[g].sum(0) for g in self.classes]).astype(np.float64)    # (n, K, H, 3, 5)
        self.item_n = np.array([len(g) for g in self.classes], dtype=np.float64)
        self.item_U = np.stack([self.U[:, g, :].sum(1) for g in self.classes])                         # (n, G, K)
        lnk = np.array([math.log(k) for k in NK])
        self.wq = 1.0 / (4 * lnk)                                  # (3,)

    # ---- losses on counts arrays (..., K, H, 3, 5) with total n per cell
    def cell_loss(self, cnt, n):
        p = cnt / n
        with np.errstate(divide="ignore", invalid="ignore"):
            h = -np.where(p > 0, p * np.log(p), 0.0).sum(-1)       # (..., K, H, 3)
        return (n / self.R) * float((h.mean(axis=(-3, -2)) * self.wq).sum())

    def partition_loss(self, cells):
        return sum(self.cell_loss(self.item_counts[c].sum(0), self.item_n[c].sum()) for c in cells)

    def partition_value(self, cells):
        tot = 0.0
        for c in cells:
            tot += float(self.item_U[c].sum(0).max(axis=-1).sum())
        return tot / (self.G * self.R)

    def config_partition_loss_value(self, label):
        """Loss and value of a partition of configurations by an arbitrary per-configuration label (used for factor-subset codes)."""
        groups = defaultdict(list)
        for r, l in enumerate(label):
            groups[l].append(r)
        loss = value = 0.0
        for g in groups.values():
            cnt = self.onehot[g].sum(0).astype(np.float64)
            loss += self.cell_loss(cnt, len(g))
            value += float(self.U[:, g, :].sum(1).max(axis=-1).sum())
        return loss, value / (self.G * self.R), len(groups)


def factor_subsets(P):
    names = ["layout", "za", "zb", "zq", "zt"]
    out = []
    for r in range(len(names) + 1):
        for sub in itertools.combinations(names, r):
            label = [tuple(int(P.f[n][i]) for n in sub) for i in range(P.R)]
            loss, val, ncell = P.config_partition_loss_value(label)
            out.append(dict(factors=list(sub), cells=ncell, bits=math.ceil(math.log2(max(ncell, 1))), loss=loss, value=val))
    return out


def agglomerate(P, mode, rng=None, delta=0.0):
    """Greedy merging of the predictive classes from n down to 1 cell. mode 'loss' merges to minimise the increase in prediction loss,
    mode 'value' to minimise the loss of decision value. With rng and delta, a merge is drawn uniformly among those whose cost is within
    (1 + delta) of the cheapest (near-optimal exploration; not exhaustive)."""
    n = len(P.item_n)
    cells = {i: [i] for i in range(n)}
    cnt = {i: P.item_counts[i].copy() for i in range(n)}
    nn_ = {i: P.item_n[i] for i in range(n)}
    Ucell = {i: P.item_U[i].copy() for i in range(n)}
    lossc = {i: P.cell_loss(cnt[i], nn_[i]) for i in range(n)}
    valc = {i: float(Ucell[i].max(-1).sum()) / (P.G * P.R) for i in range(n)}
    def cost(a, b):
        if mode == "loss":
            c = cnt[a] + cnt[b]
            return P.cell_loss(c, nn_[a] + nn_[b]) - lossc[a] - lossc[b]
        return valc[a] + valc[b] - float((Ucell[a] + Ucell[b]).max(-1).sum()) / (P.G * P.R)
    keys = list(cells)
    C = {(a, b): cost(a, b) for a, b in itertools.combinations(keys, 2)}
    nxt = n
    path = {}
    while True:
        k = len(cells)
        path[k] = [list(v) for v in cells.values()]
        if k == 1:
            break
        items = sorted(C.items(), key=lambda kv: kv[1])
        best = items[0][1]
        if rng is not None and delta > 0:
            lim = best + delta * max(abs(best), 1e-12) + 1e-15
            pool = [kv for kv in items if kv[1] <= lim]
            (a, b), _ = pool[rng.integers(len(pool))]
        else:
            (a, b), _ = items[0]
        cells[nxt] = cells.pop(a) + cells.pop(b)
        cnt[nxt] = cnt.pop(a) + cnt.pop(b); nn_[nxt] = nn_.pop(a) + nn_.pop(b); Ucell[nxt] = Ucell.pop(a) + Ucell.pop(b)
        lossc[nxt] = P.cell_loss(cnt[nxt], nn_[nxt]); valc[nxt] = float(Ucell[nxt].max(-1).sum()) / (P.G * P.R)
        for key in list(C):
            if a in key or b in key:
                del C[key]
        for o in list(cells):
            if o != nxt:
                C[(o, nxt)] = cost(o, nxt)
        nxt += 1
    return path


def counting_bound(P, k):
    """Certified lower bound on the world prediction loss of any partition of the histories into at most k cells: per coordinate,
    I(Y; cell) <= min(H(cell), I(Y; history)) <= min(ln k, I(Y; history))."""
    cnt_all = P.item_counts.sum(0)
    n = P.item_n.sum()
    p = cnt_all / n
    with np.errstate(divide="ignore", invalid="ignore"):
        hy = -np.where(p > 0, p * np.log(p), 0.0).sum(-1)                 # (K, H, 3)
    # conditional entropy given the (class-level) history
    pc = P.item_counts / P.item_n[:, None, None, None, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        hc = -np.where(pc > 0, pc * np.log(pc), 0.0).sum(-1)               # (n, K, H, 3)
    hyx = (P.item_n[:, None, None, None] * hc).sum(0) / n
    ixy = hy - hyx
    lb = hy - np.minimum(math.log(k), ixy)
    return float((lb.mean(axis=(0, 1)) * P.wq).sum())


def label_from_cells(P, cells):
    lab = np.zeros(P.R, dtype=np.int64)
    for ci, c in enumerate(cells):
        for it in c:
            lab[P.classes[it]] = ci
    return lab


def sequential_bits(P, label):
    sb = I.sequential_bounds(P.Str, [int(x) for x in label])
    cl = I.greedy_machine(P.Str, [int(x) for x in label])
    w = I.build_witness(P.Str, sb, [int(x) for x in label], cl)
    sizes = [len(set(c.values())) for c in cl]
    return dict(terminal_cells=len(set(label.tolist())), terminal_bits=math.ceil(math.log2(max(len(set(label.tolist())), 1))), machine_max_states=max(sizes),
                machine_bits=w["bits"], lower_bound_states=int(max(sb["L"])), exact=bool(w["exact"] and w["deterministic"]))


def main():
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    P = Pop()
    res = dict(population="training support, 880 configurations", history_groups=len(P.hist_groups), predictive_classes=len(P.classes),
               tile_colours_determined_by_history=P.tile_determined_by_history, test_units_enumerated=0)
    base_loss, base_val, _ = P.config_partition_loss_value([0] * P.R)
    fine_loss = P.partition_loss([[i] for i in range(len(P.classes))])
    fine_val = P.partition_value([[i] for i in range(len(P.classes))])
    res["state_free"] = dict(loss=base_loss, value=base_val)
    res["full_history"] = dict(loss=fine_loss, value=fine_val)
    res["factor_subsets"] = factor_subsets(P)
    # agglomerative paths
    pl = agglomerate(P, "loss")
    pv = agglomerate(P, "value")
    ks = [2 ** b for b in range(0, 9)]
    ks = [k for k in ks if k <= len(P.classes)]
    frontier = {}
    for k in ks:
        cl_, cv_ = pl[k], pv[k]
        frontier[k] = dict(bits=int(math.log2(k)),
                           prediction_greedy=dict(loss=P.partition_loss(cl_), value=P.partition_value(cl_)),
                           decision_greedy=dict(loss=P.partition_loss(cv_), value=P.partition_value(cv_)),
                           certified_loss_lower_bound=counting_bound(P, k), certified_value_upper_bound=fine_val)
    res["terminal_frontier"] = frontier
    # near-optimal prediction exploration
    rng = np.random.default_rng(0)
    explore = {}
    for delta in (0.05, 0.25, 1.0):
        runs = [agglomerate(P, "loss", rng, delta) for _ in range(12)]
        for k in ks:
            ls = [P.partition_loss(r[k]) for r in runs]
            vs = [P.partition_value(r[k]) for r in runs]
            explore.setdefault(str(delta), {})[str(k)] = dict(loss_min=min(ls), loss_max=max(ls), value_min=min(vs), value_max=max(vs))
    res["near_optimal_prediction_exploration"] = dict(runs_per_setting=12, note="randomised greedy, not exhaustive; samples only", by_delta=explore)
    # sequential realisability of selected partitions
    seq = {}
    for k in (4, 16, 64):
        if k in pl:
            seq[f"prediction_greedy_k{k}"] = sequential_bits(P, label_from_cells(P, pl[k]))
            seq[f"decision_greedy_k{k}"] = sequential_bits(P, label_from_cells(P, pv[k]))
    res["sequential_realisability_of_terminal_partitions"] = seq
    res["wall_seconds"] = round(time.time() - t0, 1)
    json.dump(res, open(f"{OUT}/budget_frontier_results.json", "w"), indent=1, default=str)
    print(json.dumps(dict(history_groups=res["history_groups"], classes=res["predictive_classes"], tiles_determined=res["tile_colours_determined_by_history"],
                          state_free=res["state_free"], full=res["full_history"]), indent=1))
    for k, v in frontier.items():
        print(k, {a: (round(b, 5) if isinstance(b, float) else {c: round(d, 5) for c, d in b.items()}) for a, b in v.items() if a != "bits"})


if __name__ == "__main__":
    main()
