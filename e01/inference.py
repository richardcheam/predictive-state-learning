"""Exact information sets, Bayes oracles, information requirements and capacity witnesses on the finite support.

Everything here is exact integer / Fraction arithmetic on enumerated configurations. The relevant world (script, za, zb,
zq) is enumerated with the real MiniGrid simulator; distractors are independent and handled by factorisation, which the
tests check against explicit enumeration of the product.
"""
from __future__ import annotations

import hashlib
import itertools
import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from fractions import Fraction

import numpy as np

from . import world as W


def _h(*parts) -> int:
    m = hashlib.blake2b(digest_size=8)
    for p in parts:
        m.update(p if isinstance(p, bytes) else repr(p).encode())
        m.update(b"|")
    return int.from_bytes(m.digest(), "big")


# ---------------- utilities (objectives g) over outcome features y = (carry_red, carry_blue, carry_yellow, carry_purple, end_red) --------
UTILITIES_OBS = {  # over observation-measurable features only (y[0..3] = carried key colour)
    "carry_red": lambda y: y[0],
    "carry_blue": lambda y: y[1],
    "carry_yellow": lambda y: y[2],
    "carry_purple": lambda y: y[3],
    "red_or_blue": lambda y: y[0] | y[1],
    "key_not_red": lambda y: (y[0] | y[1] | y[2] | y[3]) & (1 - y[0]),
}
UTILITIES_STATE = {  # use the tile feature y[4], which a single candidate often cannot observe
    "end_on_red_tile": lambda y: y[4],
    "red_and_end_red": lambda y: y[0] & y[4],
}


@dataclass
class Support:
    """Enumerated relevant support for a set of layouts and one candidate bank."""
    layouts: dict            # layout name -> Layout (script names are "<layout>/<script>")
    T: int
    bank: list
    scripts: dict            # name -> action tuple
    configs: list            # (script, za, zb, zq, zt)
    actions: np.ndarray      # (R, T)
    obs_keys: np.ndarray     # (R, T+1) hash of each observation image
    fut: np.ndarray          # (R, K) hash of future observation sequence under each candidate
    Y: np.ndarray            # (R, K, 4) outcome features
    loc: np.ndarray = None   # (R, K, H) local (observation, action) keys of each candidate step
    chg: np.ndarray = None   # (R, K, H) bool: the step changes an outcome feature (outcome-relevant transition)
    explore_loc: list = None # per config: local keys of the exploration steps
    zs: list = field(default_factory=list)

    @property
    def R(self):
        return len(self.configs)

    @property
    def K(self):
        return len(self.bank)


def build_support(layouts, bank, T=None):
    """Enumerate every (layout, exploration script, z) configuration with the real simulator."""
    layouts = list(layouts) if isinstance(layouts, (list, tuple)) else [layouts]
    if T is None:
        T = W.script_length(layouts)
    scripts = {f"{L.name}/{n}": W.build_script(L, n, T) for L in layouts for n in L.paths}
    by_name = {L.name: L for L in layouts}
    configs = [(f"{L.name}/{n}", za, zb, zq, zt) for L in layouts for n in L.paths for za in W.KEY_COLOURS
               for zb in W.KEY_COLOURS for zq in W.TILE_COLOURS for zt in W.TILE_COLOURS]
    R, K, F = len(configs), len(bank), len(W.FEATURE_NAMES)
    actions = np.zeros((R, T), dtype=np.int64)
    obs_keys = np.zeros((R, T + 1), dtype=np.uint64)
    fut = np.zeros((R, K), dtype=np.uint64)
    Y = np.zeros((R, K, F), dtype=np.int8)
    loc = np.zeros((R, K, W.H), dtype=np.int64)
    chg = np.zeros((R, K, W.H), dtype=bool)
    explore_loc = []
    for i, (n, za, zb, zq, zt) in enumerate(configs):
        actions[i] = scripts[n]
        env, imgs = W.explore(by_name[n.split("/")[0]], (za, zb, zq, zt), scripts[n])
        assert all((im[:, 0, 0] == 0).all() for im in imgs), "far row must be unseen so the overlay occludes nothing"
        obs_keys[i] = [_h(im.tobytes()) for im in imgs]
        explore_loc.append([W.local_key(imgs[t], scripts[n][t]) for t in range(T)])
        for k, seq in enumerate(bank):
            fi, feat, lk, cg = W.run_candidate(env, seq)
            assert all((im[:, 0, 0] == 0).all() for im in fi)
            fut[i, k] = _h(*[im.tobytes() for im in fi])
            Y[i, k] = feat
            loc[i, k] = lk
            chg[i, k] = cg
    return Support(by_name, T, bank, scripts, configs, actions, obs_keys, fut, Y, loc, chg, explore_loc)


def subset_bank(S: Support, cols):
    """Support restricted to a subset of candidate columns (no re-simulation)."""
    cols = list(cols)
    return Support(S.layouts, S.T, [S.bank[c] for c in cols], S.scripts, S.configs, S.actions, S.obs_keys,
                   S.fut[:, cols], S.Y[:, cols], None if S.loc is None else S.loc[:, cols],
                   None if S.chg is None else S.chg[:, cols], S.explore_loc)


def subset_configs(S: Support, idx):
    """Support restricted to a subset of configurations (no re-simulation)."""
    idx = list(idx)
    return Support(S.layouts, S.T, S.bank, S.scripts, [S.configs[i] for i in idx], S.actions[idx], S.obs_keys[idx], S.fut[idx],
                   S.Y[idx], None if S.loc is None else S.loc[idx], None if S.chg is None else S.chg[idx],
                   None if S.explore_loc is None else [S.explore_loc[i] for i in idx])


def utility_tables(S: Support, utilities: dict):
    """(G, R, K) integer table of U_g(y(s_T, a)) (binary utilities)."""
    return np.stack([np.apply_along_axis(lambda y: f(y), 2, S.Y.astype(np.int64)) for f in utilities.values()])


# ---------------- information sets ----------------

def hist_keys(S: Support):
    return [_h(S.actions[i].tobytes(), S.obs_keys[i].tobytes()) for i in range(S.R)]


def groups(keys):
    g = defaultdict(list)
    for i, k in enumerate(keys):
        g[k].append(i)
    return g


def predictive_signatures(S: Support, hkeys):
    """For each history: signature = per-candidate distribution of the future observation sequence."""
    sig = {}
    for k, idx in groups(hkeys).items():
        n = len(idx)
        per_a = []
        for a in range(S.K):
            c = Counter(S.fut[idx, a].tolist())
            per_a.append(tuple(sorted((f, Fraction(v, n)) for f, v in c.items())))
        sig[k] = _h(tuple(per_a))
    return sig


def bayes_choice(U, idx):
    """Lowest-index argmax over candidates of the summed utility over configs idx; U: (G,R,K) -> (G,) choices."""
    sc = U[:, idx, :].sum(axis=1)  # proportional to posterior expected utility under a uniform prior
    return sc.argmax(axis=1)


def decisions_by_info_set(U, info_keys, R):
    """Per-config Bayes choice (G,R) when the information set of config r is info_keys[r]."""
    G = U.shape[0]
    choice = np.zeros((G, R), dtype=np.int64)
    dec = {}
    for k, idx in groups(info_keys).items():
        c = bayes_choice(U, idx)
        dec[k] = tuple(int(x) for x in c)
        choice[:, idx] = c[:, None]
    return choice, dec


def value(U, choice):
    G, R, K = U.shape
    tot = sum(int(U[g, np.arange(R), choice[g]].sum()) for g in range(G))
    return Fraction(tot, G * R)


def oracles(S: Support, U):
    """Values of the exact oracles and the predictive-class oracle (protocol §3)."""
    R = S.R
    hk = hist_keys(S)
    ok = S.obs_keys[:, -1].tolist()
    sig = predictive_signatures(S, hk)
    pk = [sig[k] for k in hk]
    out = {}
    ch_s = U.argmax(axis=2)
    out["V_s"] = value(U, ch_s)
    ch_h, dec_h = decisions_by_info_set(U, hk, R)
    out["V_h"] = value(U, ch_h)
    ch_o, _ = decisions_by_info_set(U, ok, R)
    out["V_o"] = value(U, ch_o)
    ch_p, _ = decisions_by_info_set(U, pk, R)
    out["V_pi"] = value(U, ch_p)
    out["EVM"] = out["V_h"] - out["V_o"]
    out["unavailable_loss"] = out["V_s"] - out["V_h"]
    out["pred_insufficiency_loss"] = out["V_h"] - out["V_pi"]
    out["choices"] = dict(s=ch_s, h=ch_h, o=ch_o, pi=ch_p)
    out["hist_keys"], out["obs_T_keys"], out["pred_keys"] = hk, ok, pk
    return out


# ---------------- terminal information requirements ----------------

def entropy_bits(counts):
    n = sum(counts)
    return -sum(c / n * math.log2(c / n) for c in counts if c)


def terminal_requirements(S: Support, U, o):
    hk, ok, pk = o["hist_keys"], o["obs_T_keys"], o["pred_keys"]
    _, dec_h = decisions_by_info_set(U, hk, S.R)
    hist_of = {k: idx[0] for k, idx in groups(hk).items()}
    dvec = {k: dec_h[k] for k in dec_h}
    n_dec = len(set(dvec.values()))
    by_o = defaultdict(set)
    by_o_pred = defaultdict(set)
    for k, i in hist_of.items():
        by_o[ok[i]].add(dvec[k])
        by_o_pred[ok[i]].add(pk[i])
    n_hist = len(hist_of)
    z = [c[1:] for c in S.configs]
    h_z = entropy_bits(list(Counter(z).values()))
    # H(z | o_T)
    hzo = 0.0
    for kk, idx in groups(ok).items():
        hzo += len(idx) / S.R * entropy_bits(list(Counter(z[i] for i in idx).values()))
    return dict(
        n_histories=n_hist,
        n_decision_classes=n_dec,
        R_term0=math.log2(n_dec),
        R_term=math.log2(max(len(v) for v in by_o.values())),
        n_pred_classes_rel=len(set(pk[i] for i in hist_of.values())),
        R_pred0_rel=math.log2(len(set(pk[i] for i in hist_of.values()))),
        R_pred_rel=math.log2(max(len(v) for v in by_o_pred.values())),
        H_z=h_z, H_z_given_o=hzo,
    )


# ---------------- measurability (protocol §3) ----------------

def strict_measurability(S: Support):
    """For each (candidate, feature): is y a function of the future observation sequence across the whole support?"""
    R, K, F = S.Y.shape
    ok = np.ones((K, F), dtype=bool)
    for a in range(K):
        seen = {}
        for r in range(R):
            key = int(S.fut[r, a])
            y = tuple(S.Y[r, a])
            prev = seen.setdefault(key, [y, np.ones(F, dtype=bool)])
            prev[1] &= np.array([prev[0][f] == y[f] for f in range(F)])
        for key, (y0, same) in seen.items():
            ok[a] &= same
    return ok  # (K, F)


def weak_measurability(S: Support, feature_idx, pk, hk):
    """Joint-distribution condition: within each predictive class the distribution of y[feature_idx] is identical."""
    bad = 0
    n_checks = 0
    cls = defaultdict(list)
    for k, idx in groups(hk).items():
        cls[pk[idx[0]]].append(idx)
    for p, hists in cls.items():
        if len(hists) < 2:
            continue
        for a in range(S.K):
            n_checks += 1
            dists = []
            for idx in hists:
                c = Counter(tuple(S.Y[i, a, feature_idx]) for i in idx)
                n = len(idx)
                dists.append(tuple(sorted((y, Fraction(v, n)) for y, v in c.items())))
            if len(set(dists)) > 1:
                bad += 1
    return bad == 0, bad, n_checks


# ---------------- sequential-memory bounds and witness (protocol §4) ----------------

def _prefix_suffix_keys(S: Support):
    R, T = S.R, S.T
    pref = [[0] * (T + 1) for _ in range(R)]
    suff = [[0] * (T + 1) for _ in range(R)]
    for r in range(R):
        h = _h(int(S.obs_keys[r, 0]))
        pref[r][0] = h
        for t in range(1, T + 1):
            h = _h(h, int(S.actions[r, t - 1]), int(S.obs_keys[r, t]))
            pref[r][t] = h
        s = 0
        suff[r][T] = 0
        for t in range(T - 1, -1, -1):
            s = _h(int(S.actions[r, t]), int(S.obs_keys[r, t + 1]), s)
            suff[r][t] = s
    return pref, suff


def _max_clique(nodes, adj, exact_limit=40):
    nodes = list(nodes)
    if len(nodes) <= exact_limit:
        best = []

        def bk(R_, P, X):
            nonlocal best
            if not P and not X:
                if len(R_) > len(best):
                    best = R_
                return
            if len(R_) + len(P) <= len(best):
                return
            u = max(P | X, key=lambda v: len(adj[v] & P))
            for v in list(P - adj[u]):
                bk(R_ + [v], P & adj[v], X & adj[v])
                P = P - {v}
                X = X | {v}

        bk([], set(nodes), set())
        return len(best), True
    order = sorted(nodes, key=lambda v: -len(adj[v]))
    best = 0
    for s in order[:20]:
        cl = [s]
        for v in order:
            if v not in cl and all(v in adj[u] for u in cl):
                cl.append(v)
        best = max(best, len(cl))
    return best, False


def sequential_bounds(S: Support, dec_of_config):
    """Per-time lower bound L_t (pairwise-incompatible prefixes) and upper bound U_t (valid equivalence).

    dec_of_config[r] is the terminal decision vector (hashable) of config r's full history.
    Returns dict with L, U lists, exactness flags, and the witness machine tables.
    """
    pref, suff = _prefix_suffix_keys(S)
    T = S.T
    L, U, Lexact = [], [], []
    class_of = []
    for t in range(T + 1):
        by_p = defaultdict(set)
        for r in range(S.R):
            by_p[pref[r][t]].add((suff[r][t], dec_of_config[r]))
        sig_ids = {}
        cls = {}
        for p, sg in by_p.items():
            cls[p] = sig_ids.setdefault(frozenset(sg), len(sig_ids))
        U.append(len(sig_ids))
        class_of.append(cls)
        # incompatibility graph over distinct prefixes
        by_w = defaultdict(lambda: defaultdict(set))
        for p, sg in by_p.items():
            for w, d in sg:
                by_w[w][d].add(p)
        adj = {p: set() for p in by_p}
        for w, dm in by_w.items():
            ds = list(dm)
            for i in range(len(ds)):
                for j in range(i + 1, len(ds)):
                    for p in dm[ds[i]]:
                        for q in dm[ds[j]]:
                            adj[p].add(q)
                            adj[q].add(p)
        l, ex = _max_clique(adj.keys(), adj)
        L.append(l)
        Lexact.append(ex)
    return dict(L=L, U=U, L_exact=Lexact, pref=pref, class_of=class_of)


def greedy_machine(S: Support, dec_of_config):
    """Constructive time-indexed machine, built backwards, tighter than the protocol's equivalence upper bound.

    Classes at T are terminal decision vectors. At t < T two prefixes may share a class unless some input
    (action, observation) feasible from both leads to different classes at t + 1. Greedy colouring of that conflict
    graph gives a valid deterministic machine with exact decisions (verified in build_witness).
    """
    pref, _ = _prefix_suffix_keys(S)
    T = S.T
    class_of = [None] * (T + 1)
    ids = {}
    class_of[T] = {pref[r][T]: ids.setdefault(dec_of_config[r], len(ids)) for r in range(S.R)}
    for t in range(T - 1, -1, -1):
        succ = defaultdict(dict)  # prefix -> {input: next class}
        for r in range(S.R):
            x = (int(S.actions[r, t]), int(S.obs_keys[r, t + 1]))
            succ[pref[r][t]][x] = class_of[t + 1][pref[r][t + 1]]
        ps = list(succ)
        conflict = {p: set() for p in ps}
        for i in range(len(ps)):
            for j in range(i + 1, len(ps)):
                a, b = succ[ps[i]], succ[ps[j]]
                if any(x in b and b[x] != c for x, c in a.items()):
                    conflict[ps[i]].add(ps[j])
                    conflict[ps[j]].add(ps[i])
        colour = {}
        for p in sorted(ps, key=lambda q: -len(conflict[q])):
            used = {colour[q] for q in conflict[p] if q in colour}
            c = 0
            while c in used:
                c += 1
            colour[p] = c
        class_of[t] = colour
    return class_of


def build_witness(S: Support, sb, dec_of_config, class_of=None):
    """Explicit time-indexed machine; verify determinism and exact decisions on every configuration."""
    T = S.T
    pref = sb["pref"]
    class_of = class_of or sb["class_of"]
    trans = [dict() for _ in range(T)]
    ok = True
    for r in range(S.R):
        for t in range(T):
            key = (class_of[t][pref[r][t]], int(S.actions[r, t]), int(S.obs_keys[r, t + 1]))
            nxt = class_of[t + 1][pref[r][t + 1]]
            if trans[t].setdefault(key, nxt) != nxt:
                ok = False
    readout = {}
    for r in range(S.R):
        c = class_of[T][pref[r][T]]
        if readout.setdefault(c, dec_of_config[r]) != dec_of_config[r]:
            ok = False
    # simulate
    correct = 0
    for r in range(S.R):
        c = class_of[0][pref[r][0]]
        for t in range(T):
            c = trans[t][(c, int(S.actions[r, t]), int(S.obs_keys[r, t + 1]))]
        correct += readout[c] == dec_of_config[r]
    bits_per_time = [math.ceil(math.log2(max(len(set(class_of[t].values())), 1))) if len(set(class_of[t].values())) > 1 else 0
                     for t in range(T + 1)]
    return dict(deterministic=ok, exact=correct == S.R, bits=max(bits_per_time), bits_per_time=bits_per_time)


def predictive_machine(S: Support, o):
    """Sequential *predictive* machine (state-only readout): terminal label = the history-level predictive class pi(h_T).

    The decision equivalence bound is not a valid bound for prediction, so the predictive bounds are built with the
    predictive class as the label: lower bound = max pairwise-incompatible prefixes, upper bound = verified constructive
    time-indexed machine (deterministic, reproduces pi(h_T) for every configuration).
    """
    pk = o["pred_keys"]  # history-level label: configurations sharing a history share the label
    sb = sequential_bounds(S, pk)
    cl = greedy_machine(S, pk)
    wit = build_witness(S, sb, pk, cl)
    sizes = [len(set(c.values())) for c in cl]
    return dict(L=sb["L"], L_exact=all(sb["L_exact"]), U_equiv=sb["U"], greedy=sizes, witness=wit)
