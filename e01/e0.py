"""E0: encoder-distinguishability diagnostic and hardware profiling (development units only; no held-out access).

Authorised scope (decision log round 17b): limited supervised training of a small CNN on 56x56 RGB frames to check that the
key colours, floor colour and distractor symbols are learnable, with controls showing that predictions depend on the target
visual cell, plus profiling of encoder, recurrent and quantisation compute. Not an M2 pilot: no predictive objective, no
held-out result, no comparison of methods.

Usage (inside .venv-e0):  python -m e01.e0 e0 --out research/experiments/E01/m2
                          python -m e01.e0 profile --out research/experiments/E01/m2
"""
from __future__ import annotations

import argparse
import json
import math
import os
import resource
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn
from minigrid.core.constants import COLOR_TO_IDX, OBJECT_TO_IDX
from minigrid.core.grid import Grid

from . import distractors as D
from . import split as SP
from . import world as W

KEY_T, FLOOR_T, EMPTY_T, UNSEEN_T = (OBJECT_TO_IDX[k] for k in ("key", "floor", "empty", "unseen"))
KEY_IDX = [COLOR_TO_IDX[c] for c in W.KEY_COLOURS]
TILE_IDX = [COLOR_TO_IDX[c] for c in W.TILE_COLOURS]
TARGETS = {"carry": 5, "front_key": 5, "front_floor": 3, "dist0": 3, "dist1": 3, "dist2": 3}  # classes (last = none)
GROUPS = {"carried key colour (agent cell)": ["carry"], "key colour in front cell": ["front_key"],
          "floor colour in front cell": ["front_floor"], "distractor symbol (3 far-row cells)": ["dist0", "dist1", "dist2"]}
THRESH = 0.99  # provisional validation balanced accuracy


# ---------------- rendering (fast tile cache, checked against MiniGrid's own render) ----------------
_TILE_CACHE = {}


def _tile(cell, agent, vis):
    key = (tuple(int(v) for v in cell), agent, vis)
    if key not in _TILE_CACHE:
        im = np.zeros((7, 7, 3), dtype=np.uint8)
        grid, _ = Grid.decode(np.broadcast_to(np.asarray(cell, dtype=np.uint8), (7, 7, 3)).copy())
        obj = grid.get(0, 0)
        _TILE_CACHE[key] = Grid.render_tile(obj, agent_dir=3 if agent else None, highlight=vis, tile_size=8)
    return _TILE_CACHE[key]


def render_rgb(img):
    """56x56x3 RGB of an egocentric symbolic image, equal to MiniGrid's agent-POV render (checked in tests)."""
    out = np.empty((56, 56, 3), dtype=np.uint8)
    for x in range(7):
        for y in range(7):
            out[y * 8:(y + 1) * 8, x * 8:(x + 1) * 8] = _tile(img[x, y], x == 3 and y == 6, img[x, y, 0] != UNSEEN_T)
    return out


def reference_render(img):
    grid, vis = Grid.decode(img)
    return grid.render(8, agent_pos=(3, 6), agent_dir=3, highlight_mask=vis)


# ---------------- labels and data ----------------

def labels_of(base, syms):
    """Targets from a base symbolic image (before overlay) and the three overlay symbols."""
    c = base[3, 6]
    carry = KEY_IDX.index(c[1]) if c[0] == KEY_T else 4
    f = base[3, 5]
    fk = KEY_IDX.index(f[1]) if f[0] == KEY_T else 4
    ff = TILE_IDX.index(f[1]) if f[0] == FLOOR_T else 2
    return dict(carry=carry, front_key=fk, front_floor=ff, dist0=syms[0], dist1=syms[1], dist2=syms[2])


def build_pool(units, seed, cand_per_cfg=6):
    """Unique base frames (egocentric images before the distractor overlay) from exploration and candidate replays."""
    bank = W.structured_bank()
    rng = np.random.default_rng(seed)
    seen = {}
    for ly, za, zb in units:
        L = W.LAYOUTS[ly]
        T = W.script_length(L)
        for name in L.paths:
            for zq in W.TILE_COLOURS:
                for zt in W.TILE_COLOURS:
                    env, imgs = W.explore(L, (za, zb, zq, zt), W.build_script(L, name, T))
                    frames = list(imgs)
                    for k in rng.choice(len(bank), cand_per_cfg, replace=False):
                        frames += W.run_candidate(env, bank[int(k)])[0]
                    for im in frames:
                        seen.setdefault(im.tobytes(), im.copy())
    return np.stack(list(seen.values()))


def class_weights(base):
    """Sampling weights that balance the three object targets (rare keys, carried items, floors)."""
    lab = [labels_of(b, (0, 0, 0)) for b in base]
    w = np.zeros(len(base))
    for t in ("carry", "front_key", "front_floor"):
        v = np.array([l[t] for l in lab])
        cnt = np.bincount(v, minlength=TARGETS[t]).astype(float)
        w += 1.0 / cnt[v]
    return w / w.sum()


def sample(base, weights, n, rng):
    idx = rng.choice(len(base), size=n, replace=n > len(base), p=weights)
    syms = rng.integers(0, 3, size=(n, 3))
    return idx, syms


def make_images(base, idx, syms, mask=None):
    """RGB tensor (n,3,56,56) float in [0,1] plus the label arrays; `mask` blanks a target cell (control)."""
    n = len(idx)
    X = np.empty((n, 56, 56, 3), dtype=np.uint8)
    Y = {t: np.empty(n, dtype=np.int64) for t in TARGETS}
    for j in range(n):
        b = base[idx[j]]
        lab = labels_of(b, syms[j])
        im = D.overlay(b, [int(s) for s in syms[j]])
        if mask is not None:
            im = blank_cell(im, mask)
        X[j] = render_rgb(im)
        for t in TARGETS:
            Y[t][j] = lab[t]
    return torch.from_numpy(X).permute(0, 3, 1, 2).float() / 255.0, Y


def blank_cell(im, target):
    im = im.copy()
    cell = {"carry": (3, 6), "front_key": (3, 5), "front_floor": (3, 5), "dist0": (0, 0), "dist1": (1, 0), "dist2": (2, 0)}[target]
    im[cell] = (UNSEEN_T, 0, 0)
    return im


# ---------------- model ----------------

class Encoder(nn.Module):
    def __init__(self, heads, width=128):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(3, 16, 3, 2, 1), nn.ReLU(), nn.Conv2d(16, 32, 3, 2, 1), nn.ReLU(),
                                  nn.Conv2d(32, 64, 3, 2, 1), nn.ReLU(), nn.Conv2d(64, 64, 3, 1, 1), nn.ReLU())
        self.fc = nn.Sequential(nn.Flatten(), nn.Linear(64 * 7 * 7, width), nn.ReLU())
        self.heads = nn.ModuleDict({t: nn.Linear(width, TARGETS[t]) for t in heads})

    def embed(self, x):
        return self.fc(self.conv(x))

    def forward(self, x):
        e = self.embed(x)
        return {t: h(e) for t, h in self.heads.items()}


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def train(model, X, Y, seed, steps, lr=2e-3, bs=64):
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    n = X.shape[0]
    model.train()
    for _ in range(steps):
        b = torch.randint(0, n, (min(bs, n),), generator=g)
        out = model(X[b])
        loss = sum(Fn.cross_entropy(out[t], torch.from_numpy(Y[t])[b]) for t in model.heads)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    model.eval()


@torch.no_grad()
def predict(model, X, bs=512):
    outs = {t: [] for t in model.heads}
    for i in range(0, X.shape[0], bs):
        o = model(X[i:i + bs])
        for t in outs:
            outs[t].append(o[t].argmax(1).numpy())
    return {t: np.concatenate(v) for t, v in outs.items()}


def balanced_acc(pred, y):
    cls = np.unique(y)
    return float(np.mean([(pred[y == c] == c).mean() for c in cls]))


NONE_IDX = {"carry": 4, "front_key": 4, "front_floor": 2}


def colour_acc(p, y, t):
    """Balanced accuracy over the colour classes on frames where the target object is present (the 'none' class is
    legitimately inferable from geometry, so it is scored separately as presence)."""
    if t not in NONE_IDX:
        return balanced_acc(p, y)
    m = y != NONE_IDX[t]
    return balanced_acc(p[m], y[m])


def group_scores(pred, Y):
    return {g: float(np.mean([colour_acc(pred[t], Y[t], t) for t in ts])) for g, ts in GROUPS.items() if all(t in pred for t in ts)}


def presence_scores(pred, Y):
    return {t: balanced_acc(pred[t] != NONE_IDX[t], Y[t] != NONE_IDX[t]) for t in NONE_IDX if t in pred}


# ---------------- E0 ----------------

def run_e0(out, seeds=(0, 1, 2), sizes=(128, 512, 1024, 2048, 4096), n_val=3000, n_edit=1500):
    t0, c0 = time.time(), time.process_time()
    man = json.load(open(os.path.join(out, "split_manifest.json")))
    assert SP.verify_manifest(os.path.join(out, "split_manifest.json")), "manifest does not match the split rule"
    train_units = [tuple(u) for u in man["units"]["train"]]
    val_units = [tuple(u) for u in man["units"]["val"]]
    assert not set(train_units) & set(val_units)
    res = dict(manifest_sha256_test_units=man["sha256_test_units"], train_units=len(train_units), val_units=len(val_units),
               test_units_loaded=0, threshold_balanced_accuracy=THRESH, torch=torch.__version__, threads=torch.get_num_threads())
    # tile-cache render equals MiniGrid's own render
    pool_tr = build_pool(train_units, seed=100)
    pool_va = build_pool(val_units, seed=200)
    rng0 = np.random.default_rng(7)
    chk = [D.overlay(pool_tr[i], [0, 1, 2]) for i in rng0.choice(len(pool_tr), 200)]
    res["render_equals_minigrid"] = bool(all(np.array_equal(render_rgb(im), reference_render(im)) for im in chk))
    tr_bytes = {b.tobytes() for b in pool_tr}
    res["pool"] = dict(train_base_frames=len(pool_tr), val_base_frames=len(pool_va),
                       val_frames_novel_vs_train=int(sum(b.tobytes() not in tr_bytes for b in pool_va)))
    w_tr, w_va = class_weights(pool_tr), class_weights(pool_va)
    iv, sv = sample(pool_va, w_va, n_val, np.random.default_rng(11))
    Xv, Yv = make_images(pool_va, iv, sv)
    novel = np.array([pool_va[i].tobytes() not in tr_bytes for i in iv])
    res["val_class_counts"] = {t: np.bincount(Yv[t], minlength=TARGETS[t]).tolist() for t in TARGETS}
    # ---- sample-efficiency curves
    curve = {}
    models = {}
    for n in sizes:
        for s in seeds:
            rng = np.random.default_rng(1000 + 17 * s + n)
            it, st = sample(pool_tr, w_tr, n, rng)
            Xt, Yt = make_images(pool_tr, it, st)
            m = Encoder(list(TARGETS))
            ts = time.time()
            train(m, Xt, Yt, seed=s, steps=min(4000, 1000 + n))
            p = predict(m, Xv)
            sc = group_scores(p, Yv)
            sc_novel = group_scores({t: p[t][novel] for t in p}, {t: Yv[t][novel] for t in Yv}) if novel.sum() > 50 else None
            curve.setdefault(str(n), []).append(dict(seed=s, val=sc, presence=presence_scores(p, Yv), val_novel_frames=sc_novel, train_seconds=round(time.time() - ts, 1),
                                                     per_distractor_cell={t: balanced_acc(p[t], Yv[t]) for t in ("dist0", "dist1", "dist2")}))
            if n == max(sizes):
                models[f"seed{s}"] = m
                if s == seeds[0]:
                    models["main"] = m
    res["sample_efficiency"] = curve
    res["encoder_parameters"] = n_params(models["main"])
    res["val_novel_frame_fraction"] = float(novel.mean())
    # ---- dependence on the target cell (largest-N, seed-0 model)
    m = models["main"]
    rng = np.random.default_rng(23)
    ia, sa = sample(pool_va, w_va, n_edit, rng)
    ib, sb = sample(pool_va, w_va, n_edit, rng)
    lab_va = [labels_of(b, (0, 0, 0)) for b in pool_va]
    cell_of = {"carry": (3, 6), "front_key": (3, 5), "front_floor": (3, 5), "dist0": (0, 0), "dist1": (1, 0), "dist2": (2, 0)}

    def compose(target, ctx_idx, ctx_syms, tgt_idx, tgt_syms):
        """Image whose context is frame ctx and whose target cell is taken from frame tgt."""
        out_im, labs = [], []
        for j in range(len(ctx_idx)):
            c = D.overlay(pool_va[ctx_idx[j]], [int(s) for s in ctx_syms[j]])
            t = D.overlay(pool_va[tgt_idx[j]], [int(s) for s in tgt_syms[j]])
            c[cell_of[target]] = t[cell_of[target]]
            out_im.append(render_rgb(c))
            labs.append(labels_of(pool_va[tgt_idx[j]], tgt_syms[j]))
        X = torch.from_numpy(np.stack(out_im)).permute(0, 3, 1, 2).float() / 255.0
        return X, np.array([l[target] for l in labs])

    dep = {}
    for t in TARGETS:
        if t in ("carry", "front_key", "front_floor"):   # half of the B frames are forced to have a different label than A
            ib_t = ib.copy()
            for j in range(0, n_edit, 2):
                cand = [i for i in range(len(pool_va)) if lab_va[i][t] != lab_va[ia[j]][t]]
                if cand:
                    ib_t[j] = cand[int(rng.integers(len(cand)))]
        else:
            ib_t = ib
        ib_use = ib_t
        Xs, ys = compose(t, ia, sa, ib_use, sb)       # context A, target cell from B -> prediction should follow B
        Xc, yc = compose(t, ib_use, sb, ia, sa)       # context B, target cell from A -> prediction should stay A's
        _, y_orig = compose(t, ia, sa, ia, sa)
        ps, pc = predict(m, Xs)[t], predict(m, Xc)[t]
        changed = ys != y_orig
        dep[t] = dict(follow_target_cell_acc=float((ps == ys).mean()),
                      follow_target_cell_acc_where_label_changes=float((ps[changed] == ys[changed]).mean()) if changed.any() else None,
                      keep_under_context_swap_acc=float((pc == yc).mean()), n_changed=int(changed.sum()))
    res["dependence_swap_ood"] = dep
    res["dependence_swap_ood_note"] = "target cell copied from another frame into this frame's context; composites are out of the training distribution"
    # in-distribution minimal edits: change only the COLOUR of the object in the target cell (must follow), or only the
    # colour of an object in a non-target cell (must stay)
    colour_idx = {"carry": KEY_IDX, "front_key": KEY_IDX, "front_floor": TILE_IDX}
    tcell = {"carry": (3, 6), "front_key": (3, 5), "front_floor": (3, 5)}
    ocell = {"carry": (3, 5), "front_key": (3, 6), "front_floor": (3, 6)}
    otype = {"carry": KEY_T, "front_key": KEY_T, "front_floor": FLOOR_T}
    edit = {}
    for sk, mm in models.items():
        if sk == "main":
            continue
        edit[sk] = {}
        for t in colour_idx:
            rng = np.random.default_rng(31)
            ims, ys, base_ims = [], [], []
            idx_all, sy_all = sample(pool_va, w_va, 6 * n_edit, rng)
            for i, sy in zip(idx_all, sy_all):
                b = pool_va[i]
                lab = labels_of(b, sy)
                if lab[t] == NONE_IDX[t] or b[tcell[t]][0] != otype[t]:
                    continue
                new = (lab[t] + 1 + int(rng.integers(len(colour_idx[t]) - 1))) % len(colour_idx[t])
                e = b.copy(); e[tcell[t]] = (otype[t], colour_idx[t][new], e[tcell[t]][2])
                ims.append(render_rgb(D.overlay(e, [int(v) for v in sy]))); ys.append((lab[t], new))
                if len(ims) >= n_edit:
                    break
            Xe = torch.from_numpy(np.stack(ims)).permute(0, 3, 1, 2).float() / 255.0
            pe = predict(mm, Xe)[t]
            ys = np.array(ys)
            # off-target edit: change the colour of the OTHER cell's object; the target prediction must not move
            oims, oys = [], []
            for i, sy in zip(idx_all, sy_all):
                b = pool_va[i]
                lab = labels_of(b, sy)
                o = b[ocell[t]]
                if lab[t] == NONE_IDX[t] or o[0] not in (KEY_T, FLOOR_T) or t == "front_floor" and o[0] != KEY_T and o[0] != FLOOR_T:
                    continue
                pool_c = KEY_IDX if o[0] == KEY_T else TILE_IDX
                e = b.copy(); e[ocell[t]] = (o[0], pool_c[(pool_c.index(o[1]) + 1) % len(pool_c)] if o[1] in pool_c else o[1], o[2])
                oims.append(render_rgb(D.overlay(e, [int(v) for v in sy]))); oys.append(lab[t])
                if len(oims) >= n_edit:
                    break
            if oims:
                Xo = torch.from_numpy(np.stack(oims)).permute(0, 3, 1, 2).float() / 255.0
                keep = float((predict(mm, Xo)[t] == np.array(oys)).mean())
            else:
                keep = None
            edit[sk][t] = dict(n_target_edits=int(len(ys)), follows_edited_colour=float((pe == ys[:, 1]).mean()),
                               stays_at_old_colour=float((pe == ys[:, 0]).mean()), n_off_target_edits=len(oims), unchanged_under_off_target_edit=keep)
    res["dependence_colour_edit"] = edit
    dep = {t: dict(follow_target_cell_acc=float(np.mean([edit[sk][t]["follows_edited_colour"] for sk in edit])),
                   keep_under_context_swap_acc=dep[t]["keep_under_context_swap_acc"]) if t in colour_idx else dep[t] for t in dep}
    # ---- masked-cell control: a model that cannot see the target cell
    masked = {}
    n_big = max(sizes)
    it, st = sample(pool_tr, w_tr, n_big, np.random.default_rng(555))
    for t in TARGETS:
        Xt, Yt = make_images(pool_tr, it, st, mask=t)
        mm = Encoder([t])
        train(mm, Xt, Yt, seed=0, steps=2000)
        Xm, Ym = make_images(pool_va, iv, sv, mask=t)
        p = predict(mm, Xm)[t]
        y = Ym[t]
        n_col = TARGETS[t] - (1 if t in NONE_IDX else 0)
        masked[t] = dict(colour_balanced_acc=colour_acc(p, y, t), chance=1.0 / n_col)
    res["masked_cell_control"] = masked
    # ---- verdict per target group
    verdict = {}
    for g, ts in GROUPS.items():
        best = {n: float(np.mean([r["val"][g] for r in curve[str(n)]])) for n in sizes}
        reached = [n for n in sizes if best[n] >= THRESH]
        verdict[g] = dict(mean_val_balanced_accuracy_by_n=best, smallest_n_reaching_threshold=reached[0] if reached else None,
                          passes_threshold=bool(reached),
                          depends_on_target_cell=all(dep[t]["follow_target_cell_acc"] >= 0.95 and (t not in colour_idx or all((edit[sk][t]["unchanged_under_off_target_edit"] or 0) >= 0.95 for sk in edit)) for t in ts),
                          masked_control_near_chance=all(masked[t]["colour_balanced_acc"] <= masked[t]["chance"] + 0.15 for t in ts))
    res["verdict"] = verdict
    res["resources"] = dict(wall_seconds=round(time.time() - t0, 1), cpu_seconds=round(time.process_time() - c0, 1),
                            peak_rss_mb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20, 1))
    with open(os.path.join(out, "e0_results.json"), "w") as f:
        json.dump(res, f, indent=1)
    sample_efficiency_figure(res, os.path.join(out, "e0_sample_efficiency.png"))
    print(json.dumps(res["verdict"], indent=1)[:1500])
    print(res["resources"])


def sample_efficiency_figure(res, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4.2))
    sizes = sorted(int(k) for k in res["sample_efficiency"])
    for g in GROUPS:
        vals = np.array([[r["val"][g] for r in res["sample_efficiency"][str(n)]] for n in sizes])
        ax.errorbar(sizes, vals.mean(1), yerr=[vals.mean(1) - vals.min(1), vals.max(1) - vals.mean(1)], marker="o", capsize=2, label=g)
    ax.axhline(res["threshold_balanced_accuracy"], color="k", ls="--", lw=0.8)
    ax.set_xscale("log"); ax.set_xlabel("training frames (development training units)"); ax.set_ylabel("validation balanced accuracy")
    ax.set_title("E0: encoder distinguishability (3 seeds, min-max bars)"); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


# ---------------- profiling: encoder, recurrent core, quantiser ----------------

class FSQ(nn.Module):
    """Finite scalar quantiser: d dimensions, L levels each (B = d log2 L bits), straight-through rounding."""
    def __init__(self, d, levels):
        super().__init__()
        self.d, self.L = d, levels

    def forward(self, z):
        u = (torch.tanh(z) + 1) / 2 * (self.L - 1)          # in [0, L-1]
        q = u + (torch.round(u) - u).detach()                 # straight-through
        return q / (self.L - 1) * 2 - 1, torch.round(u).long()


class RecurrentQuantised(nn.Module):
    """Representative M2-style computation: CNN encoder per frame -> GRU cell whose ONLY carried state is the quantised code."""
    def __init__(self, d, levels, n_actions=7, n_classes=63):
        super().__init__()
        self.enc = Encoder([], width=128)
        self.cell = nn.GRUCell(128 + n_actions, d)
        self.q = FSQ(d, levels)
        self.d, self.n_actions = d, n_actions
        self.head = nn.Linear(d, n_classes)

    def forward(self, frames, actions):
        B, T = frames.shape[:2]
        h = torch.zeros(B, self.d, device=frames.device)
        codes = []
        e = self.enc.embed(frames.flatten(0, 1)).view(B, T, -1)
        for t in range(T):
            a = Fn.one_hot(actions[:, t], self.n_actions).float()
            h, code = self.q(self.cell(torch.cat([e[:, t], a], 1), h))
            codes.append(code)
        return self.head(h), torch.stack(codes, 1)


def run_profile(out, batch=32, T=30, iters=6):
    res = dict(torch=torch.__version__, threads=torch.get_num_threads(), mps_available=bool(torch.backends.mps.is_available()),
               batch=batch, T=T, budgets={})
    t0, c0 = time.time(), time.process_time()
    enc = Encoder(list(TARGETS))
    x = torch.rand(64, 3, 56, 56)
    y = {t: torch.randint(0, TARGETS[t], (64,)) for t in TARGETS}
    opt = torch.optim.AdamW(enc.parameters())
    for _ in range(2):
        loss = sum(Fn.cross_entropy(enc(x)[t], y[t]) for t in TARGETS); opt.zero_grad(); loss.backward(); opt.step()
    ts = time.time()
    for _ in range(10):
        loss = sum(Fn.cross_entropy(enc(x)[t], y[t]) for t in TARGETS); opt.zero_grad(); loss.backward(); opt.step()
    dt = (time.time() - ts) / 10
    ts = time.time()
    with torch.no_grad():
        for _ in range(10):
            enc(x)
    di = (time.time() - ts) / 10
    res["encoder"] = dict(parameters=n_params(enc), train_step_seconds_batch64=round(dt, 4), train_frames_per_second=round(64 / dt, 1),
                          inference_frames_per_second=round(64 / di, 1))
    for B, (d, L) in {6: (6, 2), 8: (4, 4), 10: (5, 4), 12: (6, 4)}.items():
        net = RecurrentQuantised(d, L)
        opt = torch.optim.AdamW(net.parameters())
        frames = torch.rand(batch, T, 3, 56, 56)
        acts = torch.randint(0, 7, (batch, T))
        yy = torch.randint(0, 63, (batch,))
        r0 = resource.getrusage(resource.RUSAGE_SELF)
        times = []
        for i in range(iters + 1):
            ts = time.time()
            logits, codes = net(frames, acts)
            loss = Fn.cross_entropy(logits, yy); opt.zero_grad(); loss.backward(); opt.step()
            if i:
                times.append(time.time() - ts)
        # quantiser checks on this model: code capacity, empirical usage, bin-perturbation invariance
        with torch.no_grad():
            f2 = torch.rand(256, 4, 3, 56, 56)
            _, cd = net(f2, torch.randint(0, 7, (256, 4)))
            used = len({tuple(c) for c in cd[:, -1].tolist()})
            z = torch.randn(1000, d) * 2
            u = (torch.tanh(z) + 1) / 2 * (L - 1)
            near = torch.round(u) + (u - torch.round(u)) * 0.5          # move toward the bin centre, same bin
            same = bool((torch.round(near) == torch.round(u)).all())
        res["budgets"][str(B)] = dict(
            state_dims=d, levels=L, theoretical_code_capacity_bits=d * math.log2(L), distinct_codes_theoretical=L ** d,
            distinct_codes_empirical_random_inputs=used, bin_perturbation_invariant=same,
            parameters=n_params(net), train_step_seconds=round(float(np.mean(times)), 3), train_seqs_per_second=round(batch / float(np.mean(times)), 2),
            frames_per_second=round(batch * T / float(np.mean(times)), 1),
            peak_rss_mb_so_far=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20, 1))
    # extrapolation inputs (not a budget): frames per epoch over development training units
    res["dev_train_configs"] = 44 * 20
    res["epoch_seconds_estimate_B10"] = round(res["dev_train_configs"] / res["budgets"]["10"]["train_seqs_per_second"], 1)
    if torch.backends.mps.is_available():
        dev = torch.device("mps")
        net = RecurrentQuantised(5, 4).to(dev)
        opt = torch.optim.AdamW(net.parameters())
        frames = torch.rand(batch, T, 3, 56, 56, device=dev)
        acts = torch.randint(0, 7, (batch, T), device=dev)
        yy = torch.randint(0, 63, (batch,), device=dev)
        times = []
        for i in range(iters + 1):
            ts = time.time()
            logits, _ = net(frames, acts)
            loss = Fn.cross_entropy(logits, yy); opt.zero_grad(); loss.backward(); opt.step(); torch.mps.synchronize()
            if i:
                times.append(time.time() - ts)
        res["mps_B10"] = dict(train_step_seconds=round(float(np.mean(times)), 3), train_seqs_per_second=round(batch / float(np.mean(times)), 2),
                              note="local Metal GPU; not a paid resource; same code path as CPU")
    res["resources"] = dict(wall_seconds=round(time.time() - t0, 1), cpu_seconds=round(time.process_time() - c0, 1),
                            peak_rss_mb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20, 1))
    with open(os.path.join(out, "profile_results.json"), "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1)[:2500])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["e0", "profile", "manifest"])
    ap.add_argument("--out", default="research/experiments/E01/m2")
    a = ap.parse_args()
    if a.cmd == "manifest":
        m = SP.write_manifest(os.path.join(a.out, "split_manifest.json"))
        print(m["counts"], m["sha256_test_units"])
    elif a.cmd == "e0":
        run_e0(a.out)
    else:
        run_profile(a.out)


if __name__ == "__main__":
    main()
