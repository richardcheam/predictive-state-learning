"""Instance attributes, distractor-library analysis and capacity bracketing for E01 M1."""
from __future__ import annotations

import math
import random
from types import SimpleNamespace
from collections import Counter, defaultdict

import numpy as np

from . import distractors as D
from . import inference as I
from . import world as W

N_MIN = 5  # provisional support threshold (protocol §5)


def coverage_arrays(S: I.Support, n_min=N_MIN):
    """Coverage diagnostics of protocol §5 for every (config, candidate), computed over the whole bank.

    Counting unit (declared before the analysis): one occurrence = one exploration step of one configuration, so the
    exploration data are all configurations' scripted trajectories (each configuration is one sample).
      loc_frac  - fraction of the H candidate steps whose (local observation key, action) occurs >= n_min times
      chg_ok    - every outcome-changing step of the candidate replay has a covered (key, action)
      ngram_ok  - every length-3 action n-gram of the candidate occurs >= n_min times in the exploration actions
    """
    cnt = Counter(k for ks in S.explore_loc for k in ks)
    covered = np.array(sorted(k for k, v in cnt.items() if v >= n_min), dtype=np.int64)
    cov_step = np.isin(S.loc, covered)                       # (R, K, H)
    loc_frac = cov_step.mean(axis=2)
    chg_ok = (cov_step | ~S.chg).all(axis=2)
    gram = Counter()
    for r in range(S.R):
        a = S.actions[r].tolist()
        gram.update(tuple(a[i:i + 3]) for i in range(len(a) - 2))
    ok_gram = {g for g, v in gram.items() if v >= n_min}
    ng_ok_k = np.array([all(tuple(seq[i:i + 3]) in ok_gram for i in range(len(seq) - 2)) for seq in S.bank])
    return dict(loc_frac=loc_frac, loc_full=loc_frac == 1.0, chg_ok=chg_ok,
                ngram_ok=np.broadcast_to(ng_ok_k, loc_frac.shape))


def instance_attributes(S: I.Support, U, o, util_names, n_min=N_MIN):
    """Per (config, objective) attributes of protocol §3 and the evaluation-set filter.

    Evaluation-set rule (declared before the analysis): identifiable from history, decision depends on history,
    informative bank, and the *history-oracle choice* and *at least one state-optimal candidate* are each fully covered
    by the local (observation, action) diagnostic and by the outcome-transition diagnostic. The n-gram proxy is a
    labelled sensitivity condition, not part of the primary rule.
    """
    R, K = S.R, S.K
    G = U.shape[0]
    hk, ok = o["hist_keys"], o["obs_T_keys"]
    gh, go = I.groups(hk), I.groups(ok)
    cov = coverage_arrays(S, n_min)
    ch_h, ch_o = o["choices"]["h"], o["choices"]["o"]
    rows = []
    for r in range(R):
        idx_h, idx_o = gh[hk[r]], go[ok[r]]
        for g in range(G):
            ident_h = bool((U[g, idx_h, :].min(axis=0) == U[g, idx_h, :].max(axis=0)).all())
            ident_o = bool((U[g, idx_o, :].min(axis=0) == U[g, idx_o, :].max(axis=0)).all())
            dec_dep = bool(ch_h[g, r] != ch_o[g, r])
            ur = U[g, r]
            informative = bool(ur.max() > ur.min())
            opt = np.where(ur == ur.max())[0]
            c = int(ch_h[g, r])
            ch_loc, ch_chg, ch_ng = bool(cov["loc_full"][r, c]), bool(cov["chg_ok"][r, c]), bool(cov["ngram_ok"][r, c])
            opt_cov = bool((cov["loc_full"][r, opt] & cov["chg_ok"][r, opt]).any())
            base = ident_h and dec_dep and informative
            rows.append(dict(r=r, g=g, script=S.configs[r][0], ident_h=ident_h, ident_o=ident_o, dec_dep=dec_dep,
                             informative=informative, ties=int(len(opt)), chosen_loc=ch_loc, chosen_chg=ch_chg,
                             chosen_ngram=ch_ng, opt_cov=opt_cov, coverage=float(cov["loc_frac"][r, c]),
                             in_support=ch_loc,  # previous rule, kept for comparison
                             evalset=base and ch_loc and ch_chg and opt_cov,
                             ev_prev=base and ch_loc, ev_ngram=base and ch_loc and ch_chg and opt_cov and ch_ng))
    return rows


def coverage_summary(S: I.Support, n_min=N_MIN):
    """Bank-wide coverage across all candidates (not only the oracle's choice), with sensitivity to n_min."""
    out = {}
    for n in (1, n_min, 20):
        cov = coverage_arrays(S, n)
        out[f"n_min={n}"] = dict(mean_step_coverage=float(cov["loc_frac"].mean()),
                                 frac_pairs_fully_covered=float(cov["loc_full"].mean()),
                                 frac_pairs_outcome_transitions_covered=float(cov["chg_ok"].mean()),
                                 frac_candidates_ngram_covered=float(cov["ngram_ok"][0].mean()),
                                 frac_pairs_all_three=float((cov["loc_full"] & cov["chg_ok"] & cov["ngram_ok"]).mean()),
                                 frac_configs_with_any_fully_covered=float(cov["loc_full"].any(axis=1).mean()))
    return out


SPLIT_SEED = "e01-m1-split-v1"


def eval_diversity(S: I.Support, rows):
    """Effective evaluation diversity of the primary evaluation set (declared before the analysis).

    Independence unit for the carry objectives: U = (layout, za, zb). Exploration scripts and the tile factors (zq, zt)
    replicate the same decision problem; objectives are correlated repeated measures on a unit; distractor replicas are
    never counted. Splits assign whole units to train / validation / test by a hash of the unit (seeded string), so no
    unit and no replica of it crosses a split; a leave-one-layout-out split holds out whole layouts.
    """
    import hashlib

    ev = [r for r in rows if r["evalset"]]
    lay = lambda r: S.configs[r][0].split("/")[0]
    unit = lambda r: (lay(r), S.configs[r][1], S.configs[r][2])
    problems = {(unit(e["r"]), e["g"]) for e in ev}
    units = Counter(unit(e["r"]) for e in ev)
    split_of = {}
    for u in units:
        h = int.from_bytes(hashlib.blake2b(f"{SPLIT_SEED}|{u}".encode(), digest_size=4).digest(), "big") % 100
        split_of[u] = "train" if h < 60 else "val" if h < 80 else "test"
    by_split = Counter(split_of[unit(e["r"])] for e in ev)
    units_by_split = Counter(split_of.values())
    p = np.array(list(units.values()), dtype=float)
    p = p / p.sum() if len(p) else p
    per_layout = Counter(lay(e["r"]) for e in ev)
    return dict(pairs=len(ev), configs=len({e["r"] for e in ev}), units=len(units),
                decision_problems=len(problems), all_units=len({unit(r) for r in range(S.R)}),
                effective_units_inverse_simpson=float(1 / (p ** 2).sum()) if len(p) else 0.0,
                pairs_by_split=dict(by_split), units_by_split=dict(units_by_split),
                pairs_by_layout=dict(per_layout), leave_one_layout_out={l: dict(test=per_layout[l], train=len(ev) - per_layout[l])
                                                                        for l in sorted(per_layout)},
                pairs_by_objective=dict(Counter(e["g"] for e in ev)),
                splits_disjoint=all(len({split_of[unit(e["r"])] for e in ev if unit(e["r"]) == u}) == 1 for u in units))


def bank_by_layout(S: I.Support, U):
    """Per-layout informativeness of the bank (the bank was designed around layout A) and niche reach."""
    out = {}
    for L in S.layouts:
        idx = [r for r in range(S.R) if S.configs[r][0].startswith(L + "/")]
        sub = U[:, idx, :]
        nonconst = (sub.max(axis=2) > sub.min(axis=2)).mean()
        reach = int(S.Y[idx][:, :, :4].any(axis=(0, 2)).sum())
        out[L] = dict(informative_fraction=float(nonconst), candidates_reaching_a_key=reach, n_configs=len(idx))
    return out


def attribute_counts(rows):
    out = dict(generated=len(rows))
    for key in ("ident_h", "ident_o", "dec_dep", "informative", "in_support", "ev_prev", "evalset", "ev_ngram", "chosen_loc", "chosen_chg", "chosen_ngram", "opt_cov"):
        out[key] = sum(r[key] for r in rows)
    out["base"] = sum(r["ident_h"] and r["dec_dep"] and r["informative"] for r in rows)
    out["by_script"] = {}
    for sc in sorted({r["script"] for r in rows}):
        sub = [r for r in rows if r["script"] == sc]
        out["by_script"][sc] = dict(n=len(sub), **{k: sum(r[k] for r in sub) for k in
                                                   ("ident_h", "dec_dep", "informative", "in_support", "evalset")})
    out["by_layout"] = {}
    for ly in sorted({r["script"].split("/")[0] for r in rows}):
        sub = [r for r in rows if r["script"].startswith(ly + "/")]
        out["by_layout"][ly] = dict(n=len(sub), **{k: sum(r[k] for r in sub) for k in ("ident_h", "dec_dep", "informative", "ev_prev", "evalset")})
    out["mean_tie_count_when_informative"] = float(np.mean([r["ties"] for r in rows if r["informative"]] or [0]))
    return out


def evidence_age(S: I.Support):
    """Steps between a factor first becoming history-identifiable and the query, per config and factor (None = never)."""
    pref, _ = I._prefix_suffix_keys(S)
    T = S.T
    first = {name: [None] * S.R for name in ("za", "zb", "zq", "zt")}
    for t in range(T + 1):
        seen = defaultdict(lambda: [set() for _ in range(4)])
        for r in range(S.R):
            for f in range(4):
                seen[pref[r][t]][f].add(S.configs[r][1 + f])
        for r in range(S.R):
            for f, name in enumerate(("za", "zb", "zq", "zt")):
                if first[name][r] is None and len(seen[pref[r][t]][f]) == 1:
                    first[name][r] = t
    return {name: [None if x is None else T - x for x in v] for name, v in first.items()}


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


def stream_machine_sizes(lib, T, H):
    """Per-time size of a constructive sequential predictive machine for one distractor stream (label = predictive
    class of the whole past S_0..S_T, so streams with identical pasts share the label), plus a verification flag."""
    n_all, _, sig = D.terminal_classes(lib, T, H)
    st = D.states(lib)
    obs = np.array([[D.symbol(lib, s_, t) for t in range(T + 1)] for s_ in st], dtype=np.uint64)
    labels = [I._h(sig[D.seq(lib, s_, 0, T + 1)]) for s_ in st]
    P = SimpleNamespace(R=len(st), T=T, actions=np.zeros((len(st), T), dtype=np.int64), obs_keys=obs)
    sb = I.sequential_bounds(P, labels)
    cl = I.greedy_machine(P, labels)
    w = I.build_witness(P, sb, labels, cl)
    pref, _ = I._prefix_suffix_keys(P)
    by_state = [[cl[t][pref[i][t]] for i in range(len(st))] for t in range(T + 1)]  # class of each state's prefix at t
    return [len(set(c.values())) for c in cl], bool(w["deterministic"] and w["exact"]), by_state


def capacity_row(S_stats, lib, m, T):
    """Bit requirements for m distractors drawn from `lib`, combined with the relevant-world statistics."""
    n_cls, n_cls_o, _ = D.terminal_classes(lib, T, W.H)
    d_dist = m * math.log2(n_cls)
    d_dist_o = m * math.log2(n_cls_o)
    r_pred0 = S_stats["R_pred0_rel"] + d_dist
    r_pred = S_stats["R_pred_rel"] + d_dist_o
    dsz, d_ok, _ = stream_machine_sizes(lib, T, W.H)
    seq_pred_bits = max(math.log2(a) + m * math.log2(b) for a, b in zip(S_stats["pred_sizes"], dsz))
    seq_pred_lo = max(r_pred0, math.log2(max(S_stats["pred_L"])))
    hi = math.ceil(r_pred0) - 1
    return dict(m=m, lib=lib_label(lib), n_states_per_distractor=len(D.states(lib)), predictability=D.predictability(lib, T),
                classes_per_distractor=n_cls, D_dist=d_dist, R_pred0=r_pred0, seq_pred_bits_upper=seq_pred_bits,
                seq_pred_bits_lower=seq_pred_lo, distractor_machine_verified=d_ok, witness_bits=S_stats["witness_bits"],
                R_term0=S_stats["R_term0"], B_bind_range=[S_stats["witness_bits"], hi] if hi >= S_stats["witness_bits"] else None,
                B_free=math.ceil(max(r_pred0, seq_pred_bits)), rel_sizes=list(S_stats["pred_sizes"]), dist_sizes=dsz,
                decision_L_max=max(S_stats["decision_L"]),
                secondary_oT_readout=dict(D_dist_oT=d_dist_o, R_pred_oT=r_pred, R_term=S_stats["R_term"]))
