"""Instance attributes, distractor-library analysis and capacity bracketing for E01 M1."""
from __future__ import annotations

import math
import random
from collections import Counter, defaultdict

import numpy as np

from . import distractors as D
from . import inference as I
from . import world as W

N_MIN = 5  # provisional support threshold (protocol §5)


def instance_attributes(S: I.Support, U, o, util_names, n_min=N_MIN):
    """Per (config, objective) attributes of protocol §3 and the evaluation-set filter."""
    R, K = S.R, S.K
    G = U.shape[0]
    hk, ok = o["hist_keys"], o["obs_T_keys"]
    gh, go = I.groups(hk), I.groups(ok)
    cnt = Counter(k for ks in S.explore_loc for k in ks)
    covered_key = {k for k, v in cnt.items() if v >= n_min}
    ch_h, ch_o, ch_s = o["choices"]["h"], o["choices"]["o"], o["choices"]["s"]
    rows = []
    for r in range(R):
        idx_h, idx_o = gh[hk[r]], go[ok[r]]
        for g in range(G):
            ident_h = bool((U[g, idx_h, :].min(axis=0) == U[g, idx_h, :].max(axis=0)).all())
            ident_o = bool((U[g, idx_o, :].min(axis=0) == U[g, idx_o, :].max(axis=0)).all())
            dec_dep = bool(ch_h[g, r] != ch_o[g, r])
            ur = U[g, r]
            informative = bool(ur.max() > ur.min())
            ties = int((ur == ur.max()).sum())
            chosen = int(ch_h[g, r])
            cov = float(np.mean([k in covered_key for k in S.loc[r, chosen]]))
            rows.append(dict(r=r, g=g, script=S.configs[r][0], ident_h=ident_h, ident_o=ident_o, dec_dep=dec_dep,
                             informative=informative, ties=ties, coverage=cov, in_support=cov == 1.0,
                             evalset=ident_h and dec_dep and informative and cov == 1.0))
    return rows


def attribute_counts(rows):
    out = dict(generated=len(rows))
    for key in ("ident_h", "ident_o", "dec_dep", "informative", "in_support", "evalset"):
        out[key] = sum(r[key] for r in rows)
    out["by_script"] = {}
    for sc in sorted({r["script"] for r in rows}):
        sub = [r for r in rows if r["script"] == sc]
        out["by_script"][sc] = dict(n=len(sub), **{k: sum(r[k] for r in sub) for k in
                                                   ("ident_h", "dec_dep", "informative", "in_support", "evalset")})
    out["mean_tie_count_when_informative"] = float(np.mean([r["ties"] for r in rows if r["informative"]] or [0]))
    return out


def evidence_age(S: I.Support):
    """Steps between a factor first becoming history-identifiable and the query, per config and factor."""
    pref, _ = I._prefix_suffix_keys(S)
    T = S.T
    ages = {}
    for f, name in enumerate(("za", "zb", "zq", "zt")):
        age = []
        for r in range(S.R):
            first = None
            for t in range(T + 1):
                grp = [q for q in range(S.R) if pref[q][t] == pref[r][t]]
                if len({S.configs[q][1 + f] for q in grp}) == 1:
                    first = t
                    break
            age.append(None if first is None else T - first)
        ages[name] = age
    return ages


# ---------------- distractor libraries ----------------

def search_libraries(T, H, n=3000, seed=1):
    rng = random.Random(seed)
    rows, seen = [], set()
    for _ in range(n):
        ne = rng.randint(1, 3)
        lib = []
        for _ in range(ne):
            mode = rng.choice(["cyc", "end"])
            L = rng.randint(1, 3) if mode == "cyc" else rng.randint(2, 24)
            sy = tuple(rng.randrange(3) for _ in range(L))
            nph = rng.randint(1, L) if mode == "cyc" else rng.randint(1, 2)
            lib.append((mode, sy, nph))
        lib = tuple(lib)
        if lib in seen:
            continue
        seen.add(lib)
        n_cls, n_cls_o, _ = D.terminal_classes(lib, T, H)
        rows.append(dict(lib=lib, classes=n_cls, classes_oT=n_cls_o, predictability=D.predictability(lib, T),
                         n_states=len(D.states(lib))))
    return rows


def pick_pairs(rows):
    """Libraries with equal predictive information demand but widely different predictability, and the converse."""
    by = defaultdict(list)
    for r in rows:
        by[r["classes"]].append(r)
    same_demand = []
    for n_cls, v in sorted(by.items()):
        if n_cls >= 2 and len(v) > 1:
            v = sorted(v, key=lambda x: x["predictability"])
            same_demand.append((n_cls, v[0], v[-1]))
    by_p = defaultdict(list)
    for r in rows:
        by_p[round(r["predictability"], 2)].append(r)
    same_pred = []
    for p, v in sorted(by_p.items()):
        cs = sorted({x["classes"] for x in v})
        if len(cs) > 1 and p > 0:
            lo = min(v, key=lambda x: x["classes"])
            hi = max(v, key=lambda x: x["classes"])
            same_pred.append((p, lo, hi))
    return same_demand, same_pred


def lib_label(lib):
    return "+".join(f"{m}{''.join(map(str, sy))}x{nph}" for m, sy, nph in lib)


def capacity_row(S_stats, lib, m, T):
    """Bit requirements for m distractors drawn from `lib`, combined with the relevant-world statistics."""
    n_cls, n_cls_o, _ = D.terminal_classes(lib, T, W.H)
    ud = D.continuation_classes(lib, T)
    d_dist = m * math.log2(n_cls)
    d_dist_o = m * math.log2(n_cls_o)
    r_pred0 = S_stats["R_pred0_rel"] + d_dist
    r_pred = S_stats["R_pred_rel"] + d_dist_o
    u_equiv_max = max(a * b ** m for a, b in zip(S_stats["U_equiv"], ud))
    return dict(m=m, lib=lib_label(lib), n_states_per_distractor=len(D.states(lib)), predictability=D.predictability(lib, T), classes_per_distractor=n_cls,
                D_dist=d_dist, D_dist_oT=d_dist_o, R_pred0=r_pred0, R_pred_oT=r_pred,
                witness_bits=S_stats["witness_bits"], R_term0=S_stats["R_term0"], R_term=S_stats["R_term"],
                U_equiv_bits=math.log2(u_equiv_max),
                B_bind_range=[S_stats["witness_bits"], math.ceil(r_pred0) - 1] if math.ceil(r_pred0) - 1 >= S_stats["witness_bits"] else None,
                B_free=math.ceil(max(r_pred0, r_pred, math.log2(u_equiv_max))))
