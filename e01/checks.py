"""Instrument checks: replay (gate 1), exact inference vs brute force (gate 2), leakage (gate 4)."""
from __future__ import annotations

import copy
import itertools
from collections import Counter, defaultdict
from fractions import Fraction
from types import SimpleNamespace

import numpy as np

from . import analysis as A
from . import distractors as D
from . import inference as I
from . import world as W


# ---------------- gate 1: replay ----------------

def _carry(env):
    c = env.carrying
    return None if c is None else (c.type, c.color)


def state_fingerprint(env):
    """Everything about a simulator state that candidate evaluation must leave untouched."""
    return dict(hash=env.hash(), steps=env.step_count, carry=_carry(env), pos=tuple(int(v) for v in env.agent_pos),
                dir=int(env.agent_dir), grid=env.grid.encode().tobytes(), rng=repr(env.np_random.bit_generator.state),
                mission=getattr(env, "mission", None), max_steps=getattr(env, "max_steps", None), z=getattr(env, "z", None),
                attrs=tuple(sorted(k for k in vars(env) if k not in ("np_random",))))


def _reset_replay_chg(layout, z, script, seq):
    """Independent outcome-change flags: fresh environment, replay exploration, then compare features before/after each step."""
    env, _ = W.explore(layout, z, script)
    out, prev = [], env.features()
    for a in seq:
        env.step(a)
        cur = env.features()
        out.append(cur != prev)
        prev = cur
    return out


def replay_audit(layout, bank, script_names, n=60, seed=0, runner=None):
    """Gate 1, through the production candidate path.

    `runner` is the function that production code uses to evaluate a candidate from a query state (default
    world.run_candidate, the one build_support calls). For each sample: (i) the full source-state fingerprint (hash, step
    count, carried item, position, direction, grid encoding, RNG state) must be identical before and after the production
    call; (ii) the production outputs (future images, final features, local keys, outcome-change flags `chg`) must equal an independent reset-and-replay
    (fresh environment, replay exploration script, then candidate)."""
    runner = runner or W.run_candidate
    rng = np.random.default_rng(seed)
    T = W.script_length(layout)
    mismatches, mutated, checked = [], [], 0
    for _ in range(n):
        nm = script_names[rng.integers(len(script_names))]
        z = (W.KEY_COLOURS[rng.integers(len(W.KEY_COLOURS))], W.KEY_COLOURS[rng.integers(len(W.KEY_COLOURS))],
             W.TILE_COLOURS[rng.integers(2)], W.TILE_COLOURS[rng.integers(2)])
        script = W.build_script(layout, nm, T)
        env_q, imgs_e = W.explore(layout, z, script)
        seq = bank[rng.integers(len(bank))]
        before = state_fingerprint(env_q)
        imgs_p, feats_p, loc_p, chg_p = runner(env_q, seq)
        after = state_fingerprint(env_q)
        imgs_r, feats_r, hash_r = W.reset_replay(layout, z, script, seq)
        chg_r = _reset_replay_chg(layout, z, script, seq)
        prev = [imgs_e[-1]] + list(imgs_r[:-1])
        loc_r = [W.local_key(prev[t], seq[t]) for t in range(len(seq))]
        same = (len(imgs_p) == len(imgs_r) and all(np.array_equal(x, y) for x, y in zip(imgs_p, imgs_r))
                and tuple(feats_p) == tuple(feats_r) and list(loc_p) == loc_r
                and [bool(c) for c in chg_p] == chg_r)
        checked += 1
        if not same:
            mismatches.append((nm, z, seq))
        if before != after:
            mutated.append((nm, z, seq, [k for k in before if before[k] != after[k]]))
    return dict(checked=checked, mismatches=len(mismatches), source_state_violations=len(mutated),
                examples=mismatches[:3], violation_examples=mutated[:3], production_path=runner.__name__)


# ---------------- gate 4: observation interface and leakage ----------------

ALLOWED_TYPES = {"unseen", "empty", "wall", "floor", "key", "ball"}


def _rotated(layout):
    """The same world rotated by 180 degrees (positions and directions mapped), as an independent Layout."""
    rot = lambda c: (6 - c[0], 6 - c[1])
    rows = tuple(row[::-1] for row in layout.rows[::-1])
    paths = {k: [c if c == "PD" else rot(c) for c in v] for k, v in layout.paths.items()}
    return W.Layout(name=layout.name + "r", rows=rows, item_a=rot(layout.item_a), item_b=rot(layout.item_b), tile=rot(layout.tile),
                    tile2=rot(layout.tile2), start=rot(layout.start), start_dir=(layout.start_dir + 2) % 4,
                    final_dir=(layout.final_dir + 2) % 4, paths=paths, item_visits={})


def observation_interface_audit(layouts, agent_obs=None, seed=0, n=12):
    """Gate 4 (observation part). Every criterion can fail:
      shape/dtype      - agent_obs returns a bare 7x7x3 uint8 array (a dict, or extra fields, fails)
      alphabet         - object types are in the declared alphabet and the state channel is all zero (no embedded IDs)
      view-only        - mutating mission, step count and info leaves the image unchanged
      hidden state     - at the query after the `none` script, the image is identical for every (za, zb) (never seen)
      rotation         - the same world rotated by 180 degrees (positions, direction mapped) gives identical images at every
                         step: neither absolute direction nor absolute coordinates are encoded
    """
    from minigrid.core.constants import IDX_TO_OBJECT

    agent_obs = agent_obs or W.agent_observation
    eq = lambda a, b: isinstance(a, np.ndarray) and isinstance(b, np.ndarray) and a.shape == b.shape and bool((a == b).all())
    rng = np.random.default_rng(seed)
    out = dict(shape_ok=True, alphabet_ok=True, view_only_ok=True, hidden_state_ok=True, rotation_ok=True, checked=0)
    for L in layouts:
        T = W.script_length(L)
        full_keys = sorted(W.make_env(L, ("red", "blue", "red", "green")).gen_obs())
        out["privileged_fields_in_simulator_obs"] = [k for k in full_keys if k != "image"]
        for _ in range(n):
            z = tuple(W.KEY_COLOURS[rng.integers(len(W.KEY_COLOURS))] if i < 2 else W.TILE_COLOURS[rng.integers(2)] for i in range(4))
            nm = list(L.paths)[rng.integers(len(L.paths))]
            script = W.build_script(L, nm, T)
            env = W.make_env(L, z)
            ob = agent_obs(env)
            if not (isinstance(ob, np.ndarray) and ob.shape == (7, 7, 3) and ob.dtype == np.uint8):
                out["shape_ok"] = False
                continue
            for a in script:
                env.step(a)
                ob = agent_obs(env)
                if not (isinstance(ob, np.ndarray) and ob.shape == (7, 7, 3)):
                    out["shape_ok"] = False
                    break
                types = {IDX_TO_OBJECT[int(t)] for t in np.unique(ob[:, :, 0])}
                if not types <= ALLOWED_TYPES or ob[:, :, 2].any():
                    out["alphabet_ok"] = False
                keep = ob.copy()
                old_mission, old_steps = env.mission, env.step_count
                for shift in (1, 2, 3, 5, 17):
                    env.mission, env.step_count = "something else", old_steps + shift
                    if not eq(keep, agent_obs(env)):
                        out["view_only_ok"] = False
                env.mission, env.step_count = old_mission, old_steps
            out["checked"] += 1
        # hidden state never seen: `none` script, query image independent of (za, zb)
        ims = set()
        for za in (W.KEY_COLOURS if L.name != "V" else ()):  # the visible control shows the keys by design
            for zb in W.KEY_COLOURS:
                env = W.make_env(L, (za, zb, "red", "green"))
                for a in W.build_script(L, "none", T):
                    env.step(a)
                ob_ = agent_obs(env)
                ims.add(ob_.tobytes() if isinstance(ob_, np.ndarray) else repr(ob_))
        if len(ims) > 1:
            out["hidden_state_ok"] = False
        # tile-colour factors (zq, zt): the image may differ only in cells showing a floor tile (the colour is observable
        # when the tile is in view, by design); everywhere else it must be identical, at every step of a random script
        for _ in range(max(2, n // 3)):
            za, zb = (W.KEY_COLOURS[rng.integers(len(W.KEY_COLOURS))] for _ in range(2))
            nm = list(L.paths)[rng.integers(len(L.paths))]
            script = W.build_script(L, nm, T)
            envs = [W.make_env(L, (za, zb, c1, c2)) for c1, c2 in (("red", "green"), ("green", "red"), ("green", "green"))]
            for step in range(len(script) + 1):
                if step:
                    for e_ in envs:
                        e_.step(script[step - 1])
                obs_ = [agent_obs(e_) for e_ in envs]
                if not all(isinstance(o, np.ndarray) and o.shape == (7, 7, 3) for o in obs_):
                    out["shape_ok"] = False
                    break
                floor_idx = [k for k, v in IDX_TO_OBJECT.items() if v == "floor"][0]
                keepm = np.ones((7, 7), dtype=bool)
                for o in obs_:
                    keepm &= o[:, :, 0] != floor_idx
                for o in obs_[1:]:
                    if not np.array_equal(o[keepm], obs_[0][keepm]):
                        out["hidden_state_ok"] = False
        # rotation test
        R = _rotated(L)
        same = True
        for z in (("red", "blue", "green", "red"), ("yellow", "purple", "red", "green"), ("blue", "red", "green", "green")):
            e1, e2 = W.make_env(L, z), W.make_env(R, z)
            same = same and eq(agent_obs(e1), agent_obs(e2))
            for a in W.build_script(L, "ab", T):
                e1.step(a)
                e2.step(a)
                same = same and eq(agent_obs(e1), agent_obs(e2))
        if not same:
            out["rotation_ok"] = False
    return out


def leakage_audit(S: I.Support, agent_obs=None, layouts=None):
    """Gate 4: observation interface (fail-capable tests above) and the action-only posterior over z."""
    layouts = layouts or [S.layouts[k] for k in S.layouts]
    structural = observation_interface_audit(layouts, agent_obs)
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

def product_audit(layout, bank, cols, lib, m=1, keep=None):
    """Brute-force product audit for ONE layout (it audits factorisation and machine construction, not support size).
    `keep` optionally restricts the relevant configurations (bounded memory: the pairwise history comparison is N x N x T)."""
    import resource
    import time
    t0, c0 = time.time(), time.process_time()
    """Enumerate the full product (relevant config x distractor states) with the real simulator and overlay and
    compare brute-force posteriors / oracles / predictive classes / sequential bounds with the factorised values."""
    H = W.H
    sub_bank = [bank[c] for c in cols]
    S = I.build_support(layout, sub_bank)
    if keep is not None:
        S = I.subset_configs(S, [i for i, c in enumerate(S.configs) if keep(c)])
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
    # the constructed PREDICTIVE product machine (relevant machine x one verified machine per distractor) on the brute-force
    # product: deterministic, reproduces the brute-force predictive class, and uses at most rel_t x dist_t^m states at t
    pm_cl = I.greedy_machine(S, o["pred_keys"])
    pref_rel, _ = I._prefix_suffix_keys(S)
    d_sizes, d_ok, d_cls = A.stream_machine_sizes(lib, T, H)
    rel_sizes = [len(set(c.values())) for c in pm_cl]
    trans, readout, det, exact = {}, {}, True, True
    seen = [set() for _ in range(T + 1)]
    for c, (r, cb) in enumerate(cfg):
        st = [(pm_cl[t][pref_rel[r][t]], tuple(d_cls[t][d] for d in cb)) for t in range(T + 1)]
        for t in range(T + 1):
            seen[t].add(st[t])
        for t in range(T):
            key = (t, st[t], int(acts[c, t]), int(obs[c, t + 1]))
            if trans.setdefault(key, st[t + 1]) != st[t + 1]:
                det = False
        if readout.setdefault(st[T], sigs[c]) != sigs[c]:
            exact = False
    used = [len(x) for x in seen]
    out["predictive_product_machine"] = dict(
        deterministic=det, exact=exact, distractor_machine_verified=d_ok, states_used=used, relevant_sizes=rel_sizes,
        distractor_sizes=d_sizes, bound_per_t=[a * b ** m for a, b in zip(rel_sizes, d_sizes)],
        within_bound=all(u <= a * b ** m for u, a, b in zip(used, rel_sizes, d_sizes)),
        terminal_equals_brute_force_classes=used[-1] == n_classes_bf, brute_force_terminal_classes=n_classes_bf)
    out["budget"] = dict(layout=layout.name, m=m, n_relevant_configs=S.R, n_product_configs=N, n_candidates=S.K,
                         wall_seconds=round(time.time() - t0, 1), cpu_seconds=round(time.process_time() - c0, 1),
                         peak_rss_mb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20, 1),
                         pairwise_bool_array_mb=round(N * N * (T + 1) / 2 ** 20, 1))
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
            frames = [W.agent_observation(env)]
            wobs = [o0["image"]]
            for a in script:
                env.step(a)
                frames.append(W.agent_observation(env))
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
