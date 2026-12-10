"""Instrument checks: replay (gate 1), exact inference vs brute force (gate 2), leakage (gate 4)."""
from __future__ import annotations

import copy
import itertools
from collections import Counter, defaultdict
from fractions import Fraction
from types import SimpleNamespace

import numpy as np

from . import distractors as D
from . import inference as I
from . import world as W


# ---------------- gate 1: replay ----------------

def _carry(env):
    c = env.carrying
    return None if c is None else (c.type, c.color)


def replay_audit(layout, bank, script_names, n=60, seed=0):
    """Clone replay must equal reset replay (images, features, carried item, step count, state hash);
    the source environment's state must be unchanged by evaluating candidates."""
    rng = np.random.default_rng(seed)
    T = W.script_length(layout)
    mismatches, checked = [], 0
    for _ in range(n):
        nm = script_names[rng.integers(len(script_names))]
        z = (W.KEY_COLOURS[rng.integers(len(W.KEY_COLOURS))], W.KEY_COLOURS[rng.integers(len(W.KEY_COLOURS))], W.TILE_COLOURS[rng.integers(2)],
             W.TILE_COLOURS[rng.integers(2)])
        script = W.build_script(layout, nm, T)
        env_q, _ = W.explore(layout, z, script)
        before = (env_q.hash(), env_q.step_count, _carry(env_q), env_q.agent_pos.tolist() if hasattr(env_q.agent_pos, "tolist") else list(env_q.agent_pos))
        seq = bank[rng.integers(len(bank))]
        clone = copy.deepcopy(env_q)
        imgs_c = []
        for a in seq:
            clone.step(a)
            imgs_c.append(clone.image())
        feats_c = clone.features()
        imgs_r, feats_r, hash_r = W.reset_replay(layout, z, script, seq)
        # reference env state after reset replay
        ref, _ = W.explore(layout, z, script)
        for a in seq:
            ref.step(a)
        same = (all(np.array_equal(x, y) for x, y in zip(imgs_c, imgs_r)) and feats_c == feats_r
                and clone.hash() == hash_r and clone.step_count == ref.step_count
                and _carry(clone) == _carry(ref))
        after = (env_q.hash(), env_q.step_count, _carry(env_q), env_q.agent_pos.tolist() if hasattr(env_q.agent_pos, "tolist") else list(env_q.agent_pos))
        checked += 1
        if not same or before != after:
            mismatches.append((nm, z, seq))
    return dict(checked=checked, mismatches=len(mismatches), examples=mismatches[:3])


# ---------------- gate 4: leakage ----------------

def leakage_audit(S: I.Support):
    """(i) the agent-facing observation is the egocentric image only; (ii) action-only Bayes posterior over z
    equals the prior for every script in the library (observation-independent scripts)."""
    env = W.make_env(next(iter(S.layouts.values())), ("red", "blue", "red", "green"))
    full = env.gen_obs()
    exposed = env.image()
    structural = dict(
        privileged_keys_present_in_full_obs=sorted(k for k in full if k != "image"),
        exposed_type=type(exposed).__name__, exposed_shape=list(exposed.shape),
        exposed_has_mission=hasattr(exposed, "mission"),
    )
    env.mission = "changed mission"
    env.agent_dir = env.agent_dir  # direction is egocentric-only: image must not depend on mission text
    structural["image_independent_of_mission"] = bool(np.array_equal(exposed, env.image()))
    # action-only posterior
    zs = [c[1:] for c in S.configs]
    prior = Counter(zs)
    n = len(zs)
    post_equal = True
    by_actions = defaultdict(list)  # configurations that share an action sequence (possibly across layouts)
    for i in range(S.R):
        by_actions[S.actions[i].tobytes()].append(i)
    for idx in by_actions.values():
        post = Counter(zs[i] for i in idx)
        m = len(idx)
        for z in prior:
            if Fraction(post[z], m) != Fraction(prior[z], n):
                post_equal = False
    return dict(structural=structural, action_only_posterior_equals_prior=post_equal)


# ---------------- gate 2: exact inference vs brute force on the product with distractors ----------------

def product_audit(layout, bank, cols, lib, m=1):  # one layout only: this audits factorisation, not support size
    """Enumerate the full product (relevant config x distractor states) with the real simulator and overlay and
    compare brute-force posteriors / oracles / predictive classes / sequential bounds with the factorised values."""
    H = W.H
    sub_bank = [bank[c] for c in cols]
    S = I.build_support(layout, sub_bank)
    T = S.T
    dstates = D.states(lib)
    combos = list(itertools.product(range(len(dstates)), repeat=m))
    # images for every relevant config (exploration + candidate futures)
    rel_imgs, rel_fut_imgs = [], []
    for (nm, za, zb, zq, zt) in S.configs:
        env, imgs = W.explore(layout, (za, zb, zq, zt), S.scripts[nm])
        rel_imgs.append(imgs)
        rel_fut_imgs.append([W.run_candidate(env, s)[0] for s in sub_bank])
    N = S.R * len(combos)
    cfg = []
    for r in range(S.R):
        for cb in combos:
            cfg.append((r, cb))
    obs = np.zeros((N, T + 1), dtype=np.uint64)
    fut = np.zeros((N, S.K), dtype=np.uint64)
    acts = np.zeros((N, T), dtype=np.int64)
    Yp = np.zeros((N, S.K, len(W.FEATURE_NAMES)), dtype=np.int8)
    for i, (r, cb) in enumerate(cfg):
        acts[i] = S.actions[r]
        for t in range(T + 1):
            syms = [D.seq(lib, dstates[d], t, t + 1)[0] for d in cb]
            obs[i, t] = I._h(D.overlay(rel_imgs[r][t], syms).tobytes())
        for k in range(S.K):
            parts = []
            for h in range(H):
                syms = [D.seq(lib, dstates[d], T + 1 + h, T + 2 + h)[0] for d in cb]
                parts.append(D.overlay(rel_fut_imgs[r][k][h], syms).tobytes())
            fut[i, k] = I._h(*parts)
            Yp[i, k] = S.Y[r, k]
    P = SimpleNamespace(R=N, T=T, K=S.K, actions=acts, obs_keys=obs, fut=fut, Y=Yp)
    # brute-force posterior straight from p(c|h) ∝ 1[a_t(c)=a_t] 1[o_t(c)=o_t]
    same_h = (acts[:, None, :] == acts[None, :, :]).all(-1) & (obs[:, None, :] == obs[None, :, :]).all(-1)
    same_o = obs[:, None, -1] == obs[None, :, -1]
    out = {}
    # posterior sets: brute force vs factorised (relevant history group x per-distractor consistent states)
    hk_rel = I.hist_keys(S)
    dseq = [D.seq(lib, st, 0, T + 1) for st in dstates]
    bad_post = 0
    for c, (r, cb) in enumerate(cfg):
        brute = {j for j in np.where(same_h[c])[0]}
        fast = {j for j, (r2, cb2) in enumerate(cfg)
                if hk_rel[r2] == hk_rel[r] and all(dseq[a] == dseq[b] for a, b in zip(cb, cb2))}
        bad_post += brute != fast
    out["posterior_mismatches"] = int(bad_post)
    for name, uts in (("obs", I.UTILITIES_OBS), ("state", I.UTILITIES_STATE)):
        U = np.stack([np.apply_along_axis(lambda y: f(y), 2, Yp.astype(np.int64)) for f in uts.values()])
        G = U.shape[0]

        def brute_value(mask):
            tot = 0
            for c in range(N):
                members = np.where(mask[c])[0]
                for g in range(G):
                    a = int(U[g, members, :].sum(axis=0).argmax())
                    tot += int(U[g, c, a])
            return Fraction(tot, G * N)

        v_h, v_o = brute_value(same_h), brute_value(same_o)
        v_s = Fraction(int(sum(U[g, c].max() for c in range(N) for g in range(G))), G * N)
        # fast (factorised) values from the relevant-only support
        Ur = I.utility_tables(S, uts)
        o = I.oracles(S, Ur)
        out[name] = dict(brute=dict(V_s=v_s, V_h=v_h, V_o=v_o), fast=dict(V_s=o["V_s"], V_h=o["V_h"], V_o=o["V_o"]),
                         equal=(v_s, v_h, v_o) == (o["V_s"], o["V_h"], o["V_o"]))
    # predictive classes by brute force
    sigs = []
    for c in range(N):
        mem = np.where(same_h[c])[0]
        per = []
        for a in range(S.K):
            cnt = Counter(fut[mem, a].tolist())
            per.append(tuple(sorted((f, Fraction(v, len(mem))) for f, v in cnt.items())))
        sigs.append(hash(tuple(per)))
    n_classes_bf = len(set(sigs))
    by_o = defaultdict(set)
    for c in range(N):
        by_o[int(obs[c, -1])].add(sigs[c])
    max_o_bf = max(len(v) for v in by_o.values())
    Ur = I.utility_tables(S, I.UTILITIES_OBS)
    o = I.oracles(S, Ur)
    tr = I.terminal_requirements(S, Ur, o)
    n_d, n_d_o, _ = D.terminal_classes(lib, T, H)
    out["pred_classes"] = dict(brute=n_classes_bf, factorised=tr["n_pred_classes_rel"] * n_d ** m,
                               brute_with_oT=max_o_bf, factorised_with_oT=int(round(2 ** tr["R_pred_rel"])) * n_d_o ** m)
    # decision classes: unchanged by distractors
    Uf = np.stack([np.apply_along_axis(lambda y: f(y), 2, Yp.astype(np.int64)) for f in I.UTILITIES_OBS.values()])
    hk_p = [I._h(acts[i].tobytes(), obs[i].tobytes()) for i in range(N)]
    _, dec_p = I.decisions_by_info_set(Uf, hk_p, N)
    out["decision_classes"] = dict(product=len(set(dec_p.values())), relevant_only=tr["n_decision_classes"])
    # sequential upper bound on the product == relevant U x distractor U
    dc_p = [dec_p[k] for k in hk_p]
    sb_p = I.sequential_bounds(P, dc_p)
    _, dec_r = I.decisions_by_info_set(Ur, o["hist_keys"], S.R)
    sb_r = I.sequential_bounds(S, [dec_r[k] for k in o["hist_keys"]])
    ud = D.continuation_classes(lib, T)
    pred_u = [sb_r["U"][t] * ud[t] ** m for t in range(T + 1)]
    out["sequential"] = dict(U_product=sb_p["U"], U_factorised=pred_u, equal=sb_p["U"] == pred_u,
                             L_product_max=max(sb_p["L"]), L_relevant_max=max(sb_r["L"]))
    # the constructive decision witness, rebuilt on the brute-force product, is deterministic and exact
    cl_p = I.greedy_machine(P, dc_p)
    w_p = I.build_witness(P, sb_p, dc_p, cl_p)
    cl_r = I.greedy_machine(S, [dec_r[k] for k in o["hist_keys"]])
    w_r = I.build_witness(S, sb_r, [dec_r[k] for k in o["hist_keys"]], cl_r)
    out["witness"] = dict(product=dict(deterministic=w_p["deterministic"], exact=w_p["exact"], bits=w_p["bits"]),
                          relevant=dict(deterministic=w_r["deterministic"], exact=w_r["exact"], bits=w_r["bits"]))
    out["n_product_configs"] = N
    return out


# ---------------- RGB distinguishability (M2 prerequisite, protocol §2 observations) ----------------

def rgb_check(layouts, lib, seed=0, n_cfg=40):
    """56x56 RGB (8 px tiles) validation of the symbolic observation.

    (1) our decode-and-render path equals MiniGrid's own agent-POV frame (RGBImgPartialObsWrapper) on states without
    overlay; (2) distinct symbolic images give distinct RGB images (no collisions) across sampled exploration and
    candidate-replay frames, including distractor overlays; (3) tile level: the minimum number of differing pixels
    between any two distinct cell encodings that occur (non-agent cells and agent cells carrying each object).
    """
    from minigrid.core.grid import Grid
    from minigrid.wrappers import RGBImgPartialObsWrapper

    rng = np.random.default_rng(seed)

    def render(image):
        grid, vis = Grid.decode(image)  # MiniGridEnv.get_pov_render highlights visible cells (highlight=True)
        return grid.render(8, agent_pos=(3, 6), agent_dir=3, highlight_mask=vis)

    out = dict(wrapper_equal=0, wrapper_checked=0)
    sym, rgb = {}, {}
    cells = set()
    dstates = D.states(lib)
    bank = W.structured_bank()
    for L in layouts:
        T = W.script_length(L)
        for _ in range(n_cfg):
            nm = list(L.paths)[rng.integers(len(L.paths))]
            z = tuple(W.KEY_COLOURS[rng.integers(len(W.KEY_COLOURS))] if i < 2 else W.TILE_COLOURS[rng.integers(2)] for i in range(4))
            script = W.build_script(L, nm, T)
            env = W.make_env(L, z)
            wrapped = RGBImgPartialObsWrapper(W.Arena(L, z), tile_size=8)
            o0, _ = wrapped.reset(seed=0)
            frames = [env.image()]
            wobs = [o0["image"]]
            for a in script:
                env.step(a)
                frames.append(env.image())
                wobs.append(wrapped.step(a)[0]["image"])
            fut = W.run_candidate(env, bank[int(rng.integers(len(bank)))])[0]
            imgs = frames + fut
            for im in frames:
                for d in range(min(len(dstates), 3)):
                    syms = [D.symbol(lib, dstates[(d + i) % len(dstates)], len(sym) % 7) for i in range(3)]
                    imgs.append(D.overlay(im, syms))
            for i, im in enumerate(imgs):
                r = render(im)
                key = im.tobytes()
                sym[key] = im
                rgb.setdefault(key, r.tobytes())
                if i < len(wobs):
                    out["wrapper_checked"] += 1
                    out["wrapper_equal"] += int(np.array_equal(r, wobs[i]))
                for x in range(7):
                    for y in range(7):
                        cells.add((tuple(int(v) for v in im[x, y]), x == 3 and y == 6))
    n_sym = len(sym)
    rgb_distinct = len(set(rgb.values()))
    out.update(n_symbolic_images=n_sym, n_rgb_images=rgb_distinct, collisions=n_sym - rgb_distinct)
    # tile-level distinguishability
    def tile(cell, agent):
        im = np.full((7, 7, 3), (1, 0, 0), dtype=np.uint8)   # visible empty background
        if agent:
            im[3, 6] = cell
        else:
            im[3, 3] = cell
        r = render(im)
        return r[24:32, 24:32] if not agent else r[48:56, 24:32]
    keys = sorted(cells)
    tiles = {k: tile(k[0], k[1]) for k in keys}
    def min_pairs(sel):
        ks = [k for k in keys if sel(k)]
        best, arg = 10 ** 9, None
        for i in range(len(ks)):
            for j in range(i + 1, len(ks)):
                n = int((tiles[ks[i]] != tiles[ks[j]]).any(axis=2).sum())
                if n < best:
                    best, arg = n, (ks[i][0], ks[j][0])
        return dict(n_cells=len(ks), min_differing_pixels=best if best < 10 ** 9 else None, pair=arg)
    out["tile_level"] = dict(non_agent=min_pairs(lambda k: not k[1]), agent_cell=min_pairs(lambda k: k[1]),
                             tile_pixels=64)
    return out
