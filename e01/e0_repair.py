"""E0 repair (round 18): valid-observation interventions, error analysis of the small-sample key results, checkpoints.

Why a re-execution: the first E0 run did not save checkpoints, confusion matrices or training curves, and encoder
initialisation was not seeded, so those models cannot be recovered. This module repeats the SAME recipe (same data
construction, sizes 128..4096, 3 seeds, same architecture, same steps; no new sweep and no change to the observation
interface) with seeded initialisation, saves every checkpoint (outside git; sha256 recorded), the confusion matrices, class
frequencies, duplicate statistics and training curves, and evaluates interventions that only produce VALID observations.

Declared before running (reliable-sensitivity criteria used for the Stage 1 gate, for N = 4096 and all 3 seeds):
  S1  target-cell pairs (two real validation frames identical except the target cell, labels differ): the model reproduces
      both labels in >= 0.95 of pairs, in every class that has >= 20 pairs;
  S2  off-target invariance: (a) same base frame with a different distractor overlay, object targets keep the label in
      >= 0.95; (b) pairs of real frames identical except one non-target cell with the same target label keep the label
      in >= 0.95; (c) distractor targets keep their labels when the base frame changes (symbols fixed) in >= 0.95;
  S3  validation balanced accuracy >= 0.99 (as in E0) for every target group.
The original out-of-distribution cell-swap composite test is repeated and reported separately; it is not part of S1 to S3.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import time

import numpy as np
import torch
import torch.nn.functional as Fn

from . import distractors as D
from . import e0
from . import split as SP

E0 = e0
OBJ = ("carry", "front_key", "front_floor")
CELL = {"carry": (3, 6), "front_key": (3, 5), "front_floor": (3, 5), "dist0": (0, 0), "dist1": (1, 0), "dist2": (2, 0)}
OBJ_TYPE = {"carry": e0.KEY_T, "front_key": e0.KEY_T, "front_floor": e0.FLOOR_T}
NCOL = {"carry": 4, "front_key": 4, "front_floor": 2}
SEEDS, SIZES = (0, 1, 2), (128, 512, 1024, 2048, 4096)


def _tensor(ims):
    return torch.from_numpy(np.stack([e0.render_rgb(i) for i in ims])).permute(0, 3, 1, 2).float() / 255.0


@torch.no_grad()
def logits(model, X, bs=512):
    out = {t: [] for t in model.heads}
    for i in range(0, X.shape[0], bs):
        o = model(X[i:i + bs])
        for t in out:
            out[t].append(o[t])
    return {t: torch.cat(v) for t, v in out.items()}


def preds(model, X, restricted=False):
    lg = logits(model, X)
    out = {}
    for t, v in lg.items():
        if restricted and t in NCOL:
            v = v[:, :NCOL[t]]          # argmax over colour classes only (object assumed present)
        out[t] = v.argmax(1).numpy()
    return out


def confusion(p, y, k):
    m = np.zeros((k, k), dtype=int)
    for a, b in zip(y, p):
        m[a, b] += 1
    return m.tolist()


def train_logged(model, X, Y, seed, steps, lr=2e-3, bs=64, every=100):
    """Same recipe as e0.train; additionally returns the per-target training loss curve."""
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    n = X.shape[0]
    Yt = {t: torch.from_numpy(Y[t]) for t in model.heads}
    curve, acc = [], {t: [] for t in model.heads}
    model.train()
    for step in range(steps):
        b = torch.randint(0, n, (min(bs, n),), generator=g)
        out = model(X[b])
        ls = {t: Fn.cross_entropy(out[t], Yt[t][b]) for t in model.heads}
        loss = sum(ls.values())
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        for t in model.heads:
            acc[t].append(float((out[t].argmax(1) == Yt[t][b]).float().mean()))
        if step % every == 0 or step == steps - 1:
            curve.append(dict(step=step, **{t: round(float(v.detach()), 4) for t, v in ls.items()},
                              **{f"acc_{t}": round(float(np.mean(acc[t][-every:])), 3) for t in model.heads}))
    model.eval()
    return curve


def pair_sets(pool, rng, cap=1500):
    """Valid-observation interventions built from REAL validation frames (no synthetic cell edits)."""
    lab = [e0.labels_of(b, (0, 0, 0)) for b in pool]
    sets = {}
    for t in OBJ:
        cx, cy = CELL[t]
        groups = {}
        for i, b in enumerate(pool):
            if b[cx, cy][0] != OBJ_TYPE[t]:
                continue
            m = b.copy(); m[cx, cy] = 0
            groups.setdefault(m.tobytes(), []).append(i)
        pairs = [(i, j) for g in groups.values() for i in g for j in g if lab[i][t] != lab[j][t]]
        rng.shuffle(pairs)
        # (b) pairs identical except one non-target cell, same target label
        off = []
        for ox in range(7):
            for oy in range(7):
                if (ox, oy) == (cx, cy):
                    continue
                g2 = {}
                for i, b in enumerate(pool):
                    if b[cx, cy][0] != OBJ_TYPE[t]:
                        continue
                    m = b.copy(); m[ox, oy] = 0
                    g2.setdefault(m.tobytes(), []).append(i)
                for g in g2.values():
                    for i in g:
                        for j in g:
                            if i < j and lab[i][t] == lab[j][t] and not np.array_equal(pool[i][ox, oy], pool[j][ox, oy]):
                                off.append((i, j))
        rng.shuffle(off)
        sets[t] = dict(target_pairs=pairs[:cap], n_target_pairs_available=len(pairs), off_pairs=off[:cap], n_off_pairs_available=len(off))
    return sets, lab


def eval_interventions(model, pool, sets, lab, rng, n_sym=1500):
    res = {}
    syms = lambda n: rng.integers(0, 3, size=(n, 3))
    for t in OBJ:
        s = sets[t]
        # S1: target-cell pairs with a shared random overlay
        tp = s["target_pairs"]
        sy = syms(len(tp))
        XA = _tensor([D.overlay(pool[i], [int(v) for v in sy[k]]) for k, (i, j) in enumerate(tp)]) if tp else None
        XB = _tensor([D.overlay(pool[j], [int(v) for v in sy[k]]) for k, (i, j) in enumerate(tp)]) if tp else None
        r = {}
        if tp:
            pa, pb = preds(model, XA)[t], preds(model, XB)[t]
            ya = np.array([lab[i][t] for i, j in tp]); yb = np.array([lab[j][t] for i, j in tp])
            both = (pa == ya) & (pb == yb)
            per = {}
            for c in range(NCOL[t]):
                m = ya == c
                per[str(c)] = dict(n=int(m.sum()), follows_both=float(both[m].mean()) if m.any() else None)
            r["target_pairs"] = dict(n=len(tp), n_available=s["n_target_pairs_available"], follows_both=float(both.mean()),
                                     per_class_of_first_member=per, prediction_unchanged_but_labels_differ=float((pa == pb).mean()))
        else:
            r["target_pairs"] = dict(n=0, n_available=0)
        # S2a: same base, different overlay
        idx = [i for i in range(len(pool)) if pool[i][CELL[t]][0] == OBJ_TYPE[t]]
        if idx:
            pick = rng.choice(idx, size=n_sym)
            s1, s2 = syms(n_sym), syms(n_sym)
            p1 = preds(model, _tensor([D.overlay(pool[i], [int(v) for v in a]) for i, a in zip(pick, s1)]))[t]
            p2 = preds(model, _tensor([D.overlay(pool[i], [int(v) for v in a]) for i, a in zip(pick, s2)]))[t]
            y = np.array([lab[i][t] for i in pick])
            per = {str(c): dict(n=int((y == c).sum()), keeps=float(((p1 == y) & (p2 == y))[y == c].mean()) if (y == c).any() else None) for c in range(NCOL[t])}
            r["off_target_overlay"] = dict(n=n_sym, keeps_label_under_both_overlays=float(((p1 == y) & (p2 == y)).mean()), per_class=per)
        # S2b: real frames differing in one non-target cell
        op = s["off_pairs"]
        if op:
            sy = syms(len(op))
            pa = preds(model, _tensor([D.overlay(pool[i], [int(v) for v in sy[k]]) for k, (i, j) in enumerate(op)]))[t]
            pb = preds(model, _tensor([D.overlay(pool[j], [int(v) for v in sy[k]]) for k, (i, j) in enumerate(op)]))[t]
            y = np.array([lab[i][t] for i, j in op])
            per = {str(c): dict(n=int((y == c).sum()), keeps=float(((pa == y) & (pb == y))[y == c].mean()) if (y == c).any() else None) for c in range(NCOL[t])}
            r["off_target_cell_pairs"] = dict(n=len(op), n_available=s["n_off_pairs_available"], keeps_label=float(((pa == y) & (pb == y)).mean()), per_class=per)
        else:
            r["off_target_cell_pairs"] = dict(n=0, n_available=0)
        res[t] = r
    # S2c: distractor targets keep labels when the base frame changes with symbols fixed
    pick1, pick2 = rng.integers(0, len(pool), size=n_sym), rng.integers(0, len(pool), size=n_sym)
    sy = syms(n_sym)
    q1 = preds(model, _tensor([D.overlay(pool[i], [int(v) for v in a]) for i, a in zip(pick1, sy)]))
    q2 = preds(model, _tensor([D.overlay(pool[i], [int(v) for v in a]) for i, a in zip(pick2, sy)]))
    res["distractors"] = {f"dist{k}": float(((q1[f"dist{k}"] == sy[:, k]) & (q2[f"dist{k}"] == sy[:, k])).mean()) for k in range(3)}
    return res


def swap_composites(model, pool, lab, rng, n=1500):
    """The original out-of-distribution test (kept): copy the target cell of frame B into frame A's context."""
    out = {}
    for t in list(OBJ) + ["dist0", "dist1", "dist2"]:
        ia, ib = rng.integers(0, len(pool), size=(2, n))
        sa, sb = rng.integers(0, 3, size=(2, n, 3))
        ims, ys = [], []
        for a, b, x, y in zip(ia, ib, sa, sb):
            c = D.overlay(pool[a], [int(v) for v in x]); d = D.overlay(pool[b], [int(v) for v in y])
            c[CELL[t]] = d[CELL[t]]
            ims.append(c); ys.append(e0.labels_of(pool[b], y)[t])
        p = preds(model, _tensor(ims))[t]
        out[t] = float((p == np.array(ys)).mean())
    return out


def run(out, quick=False):
    t0, c0 = time.time(), time.process_time()
    man_path = os.path.join(out, "split_manifest.json")
    man = json.load(open(man_path))
    assert SP.verify_manifest(man_path)
    train_units = [tuple(u) for u in man["units"]["train"]]
    val_units = [tuple(u) for u in man["units"]["val"]]
    res = dict(manifest_sha256_test_units=man["sha256_test_units"], test_units_loaded=0, torch=torch.__version__, threads=torch.get_num_threads())
    pool_tr, pool_va = e0.build_pool(train_units, seed=100), e0.build_pool(val_units, seed=200)
    w_tr, w_va = e0.class_weights(pool_tr), e0.class_weights(pool_va)
    tr_bytes = {b.tobytes() for b in pool_tr}
    novel_mask_base = np.array([b.tobytes() not in tr_bytes for b in pool_va])
    sets, lab_va = pair_sets(pool_va, np.random.default_rng(5))
    lab_tr = [e0.labels_of(b, (0, 0, 0)) for b in pool_tr]
    res["pool"] = dict(train_base_frames=len(pool_tr), val_base_frames=len(pool_va), val_base_frames_unseen_in_train=int(novel_mask_base.sum()),
                       val_unseen_by_class={t: np.bincount([lab_va[i][t] for i in np.where(novel_mask_base)[0]], minlength=e0.TARGETS[t]).tolist() for t in OBJ},
                       train_class_counts_base={t: np.bincount([l[t] for l in lab_tr], minlength=e0.TARGETS[t]).tolist() for t in OBJ},
                       intervention_pairs_available={t: dict(target=sets[t]["n_target_pairs_available"], off_target_cell=sets[t]["n_off_pairs_available"]) for t in OBJ})
    iv, sv = e0.sample(pool_va, w_va, 3000, np.random.default_rng(11))
    Xv, Yv = e0.make_images(pool_va, iv, sv)
    novel_v = novel_mask_base[iv]
    res["val_class_counts"] = {t: np.bincount(Yv[t], minlength=e0.TARGETS[t]).tolist() for t in e0.TARGETS}
    res["val_unseen_draw_fraction"] = float(novel_v.mean())
    os.makedirs("checkpoints_e0", exist_ok=True)
    runs = []
    for n in (SIZES if not quick else (128,)):
        for s in SEEDS if not quick else (0,):
            rng = np.random.default_rng(1000 + 17 * s + n)
            it, st = e0.sample(pool_tr, w_tr, n, rng)           # same sampling as the first E0 run
            Xt, Yt = e0.make_images(pool_tr, it, st)
            torch.manual_seed(7000 + 31 * s + n)               # seeded initialisation (the first run did not seed it)
            m = e0.Encoder(list(e0.TARGETS))
            steps = min(4000, 1000 + n)
            ts = time.time()
            curve = train_logged(m, Xt, Yt, seed=s, steps=steps)
            ck = f"checkpoints_e0/n{n}_s{s}.pt"
            torch.save(m.state_dict(), ck)
            p_un, p_re = preds(m, Xv), preds(m, Xv, restricted=True)
            row = dict(n=n, seed=s, steps=steps, train_seconds=round(time.time() - ts, 1), checkpoint=ck,
                       checkpoint_sha256=hashlib.sha256(open(ck, "rb").read()).hexdigest(), curve=curve)
            row["train_sample"] = dict(unique_base_frames=int(len(set(it.tolist()))), draws=n,
                                       class_counts={t: np.bincount(Yt[t], minlength=e0.TARGETS[t]).tolist() for t in OBJ},
                                       base_frames_also_in_val=int(sum(pool_tr[i].tobytes() in {b.tobytes() for b in pool_va} for i in set(it.tolist()))))
            row["confusion"] = {t: confusion(p_un[t], Yv[t], e0.TARGETS[t]) for t in e0.TARGETS}
            row["val"] = dict(group_scores_unrestricted=e0.group_scores(p_un, Yv), group_scores_colour_restricted={
                g: float(np.mean([e0.balanced_acc(p_re[t][Yv[t] != e0.NONE_IDX[t]], Yv[t][Yv[t] != e0.NONE_IDX[t]]) if t in e0.NONE_IDX else e0.balanced_acc(p_re[t], Yv[t]) for t in ts]))
                for g, ts in e0.GROUPS.items()},
                presence=e0.presence_scores(p_un, Yv),
                fraction_predicting_none={t: float((p_un[t] == e0.NONE_IDX[t])[Yv[t] != e0.NONE_IDX[t]].mean()) for t in e0.NONE_IDX})
            nm = ~novel_v
            row["val_unseen_frames"] = dict(n_draws=int(novel_v.sum()), group_scores_colour_restricted=None)
            if novel_v.sum() > 30:
                sub = {t: Yv[t][novel_v] for t in Yv}
                pr = {t: p_re[t][novel_v] for t in p_re}
                row["val_unseen_frames"]["group_scores_colour_restricted"] = {
                    g: (float(np.mean([e0.balanced_acc(pr[t][sub[t] != e0.NONE_IDX[t]], sub[t][sub[t] != e0.NONE_IDX[t]]) for t in ts if t in e0.NONE_IDX and (sub[t] != e0.NONE_IDX[t]).sum() > 0]))
                        if any(t in e0.NONE_IDX and (sub[t] != e0.NONE_IDX[t]).sum() > 0 for t in ts) else None) for g, ts in e0.GROUPS.items()}
                row["val_unseen_frames"]["colour_frames_by_target"] = {t: int((sub[t] != e0.NONE_IDX[t]).sum()) for t in e0.NONE_IDX}
            ir = np.random.default_rng(900 + s)
            row["interventions"] = eval_interventions(m, pool_va, sets, lab_va, ir)
            row["swap_composites_ood"] = swap_composites(m, pool_va, lab_va, np.random.default_rng(23 + s))
            runs.append(row)
            print(n, s, row["val"]["group_scores_colour_restricted"], row["train_seconds"], flush=True)
    res["runs"] = runs
    res["resources"] = dict(wall_seconds=round(time.time() - t0, 1), cpu_seconds=round(time.process_time() - c0, 1),
                            peak_rss_mb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20, 1))
    json.dump(res, open(os.path.join(out, "e0_repair_results.json" if not quick else "e0_repair_quick.json"), "w"), indent=1)
    print(res["resources"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="research/experiments/E01/m2")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    run(a.out, a.quick)
