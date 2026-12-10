"""Round 22: CPU-only scientific design audit on existing development data (train and validation units only).

No neural training, no new simulation (the cached development rollouts of Stage 1 are loaded), no held-out access. Exact enumeration only.
Outputs research/experiments/E01/m2/design_audit/design_audit_results.json.
"""
from __future__ import annotations

import json
import math
import os
import time
from collections import Counter, defaultdict

import numpy as np

from . import distractors as D
from . import inference as I
from . import split as SP
from . import stage1 as S1
from . import world as W

OUT = "research/experiments/E01/m2/design_audit"
UTIL = S1.UTIL
GN = list(UTIL)
KC = W.KEY_COLOURS
NK = S1.NK
HOR = S1.HOR


def fl(x):
    return float(x)


# ---------------- 1. coverage ----------------

def coverage(units, tr, va, rev):
    tu = {units[i] for i in tr}
    vu = {units[i] for i in va}
    out = dict(train_units=len(tu), val_units=len(vu))
    # per layout and factor: colours seen in training
    seen = {L: dict(za={u[1] for u in tu if u[0] == L}, zb={u[2] for u in tu if u[0] == L}, pairs={(u[1], u[2]) for u in tu if u[0] == L}) for L in "ABCD"}
    seen_any = dict(za={u[1] for u in tu}, zb={u[2] for u in tu}, pairs={(u[1], u[2]) for u in tu})
    per_layout = {}
    for L in "ABCD":
        per_layout[L] = dict(train_units=sum(1 for u in tu if u[0] == L), val_units=sum(1 for u in vu if u[0] == L),
                             za_colours_seen_in_train=sorted(seen[L]["za"], key=KC.index), zb_colours_seen_in_train=sorted(seen[L]["zb"], key=KC.index),
                             train_pairs=len(seen[L]["pairs"]), pairs_possible=16)
    out["per_layout_training_coverage"] = per_layout
    rows = []
    for u in sorted(vu):
        L, za, zb = u
        rows.append(dict(unit=list(u), pair_seen_in_train_same_layout=(za, zb) in seen[L]["pairs"], za_seen_same_layout=za in seen[L]["za"],
                         zb_seen_same_layout=zb in seen[L]["zb"], za_seen_any_layout=za in seen_any["za"], zb_seen_any_layout=zb in seen_any["zb"],
                         pair_seen_any_layout=(za, zb) in seen_any["pairs"]))
    out["validation_units"] = rows
    out["validation_units_summary"] = {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k != "unit"}
    # a validation unit's joint (layout, za, zb) class is by construction absent from training (the split is by this very triple)
    out["joint_class_overlap_between_train_and_val_units"] = len(tu & vu)
    # rows: which exploration scripts reveal which factors
    out["revealed_by_script_train_support"] = {k: v for k, v in rev.items()}
    return out


# ---------------- 1b. selector structure, factor oracle, controls ----------------

def carried_index(Y):
    c = Y[..., :4].argmax(-1)
    return np.where(Y[..., :4].sum(-1) == 0, -1, c)


def explainers(S, idx_fit):
    """Per (script, candidate): which of {none, za, zb, constant colour} reproduces the carried colour on every training configuration."""
    car = carried_index(S.Y)
    za = np.array([KC.index(c[1]) for c in S.configs]); zb = np.array([KC.index(c[2]) for c in S.configs])
    scripts = sorted({c[0] for c in S.configs})
    out = {}
    for s in scripts:
        rows = np.array([i for i in idx_fit if S.configs[i][0] == s])
        for k in range(S.K):
            c = car[rows, k]
            cons = []
            if (c == -1).all():
                cons.append("none")
            if (c == za[rows]).all():
                cons.append("za")
            if (c == zb[rows]).all():
                cons.append("zb")
            for col in range(4):
                if (c == col).all():
                    cons.append(f"const{col}")
            out[(s, k)] = cons
    return out, car, za, zb


def predicted_carried(exp, s, k, a, b):
    e = exp[0] if exp else None
    if e is None:
        return None
    return {"none": -1, "za": a, "zb": b}.get(e, int(e[5:]) if e.startswith("const") else None)


def uhat_table(S, exp):
    """U_hat[s][g, k, a, b]: utility of candidate k under objective g if the key colours are (a, b), reconstructed from the training-fit selector."""
    tab = {}
    for s in sorted({c[0] for c in S.configs}):
        t = np.zeros((len(GN), S.K, 4, 4))
        for k in range(S.K):
            for a in range(4):
                for b in range(4):
                    c = predicted_carried(exp[(s, k)], s, k, a, b)
                    y = np.zeros(5, dtype=np.int64)
                    if c is not None and c >= 0:
                        y[c] = 1
                    for g, fn in enumerate(UTIL.values()):
                        t[g, k, a, b] = fn(y)
        tab[s] = t
    return tab


def best(Usum):
    return Usum.argmax(-1)                      # lowest-index argmax, as in I.bayes_choice


def design_controls(S, tr, va, rev):
    Str, Sva = I.subset_configs(S, tr), I.subset_configs(S, va)
    Utr, Uva = I.utility_tables(Str, UTIL), I.utility_tables(Sva, UTIL)
    G = Utr.shape[0]
    otr, ova = I.oracles(Str, Utr), I.oracles(Sva, Uva)
    f = lambda o: {k: fl(o[k]) for k in ("V_s", "V_h", "V_o")}
    res = dict(oracle_train_support=f(otr), oracle_val_support=f(ova))
    # exact controls on each support (own-support information sets; the decision tuples are support-dependent)
    for nm, Ssub, U in (("train_support", Str, Utr), ("val_support", Sva, Uva)):
        keys_a = [c[0] for c in Ssub.configs]
        ch_a, _ = I.decisions_by_info_set(U, keys_a, Ssub.R)
        ch_0 = np.repeat(U.sum(1).argmax(1)[:, None], Ssub.R, 1)
        res[f"action_only_{nm}"] = fl(I.value(U, ch_a)); res[f"state_free_{nm}"] = fl(I.value(U, ch_0))
    # train-fit readouts applied to validation
    def val_of(choice_fn):
        return float(np.mean([[Uva[g, r, choice_fn(r)[g]] for g in range(G)] for r in range(Sva.R)]))
    scr_tr = defaultdict(list)
    for r, c in enumerate(Str.configs):
        scr_tr[c[0]].append(r)
    tab_a = {s: Utr[:, rows, :].sum(1).argmax(1) for s, rows in scr_tr.items()}
    fb = Utr.sum(1).argmax(1)
    res["train_fit_action_only_val"] = val_of(lambda r: tab_a[Sva.configs[r][0]])
    ok_tr = defaultdict(list)
    for r, k in enumerate(Str.obs_keys[:, -1].tolist()):
        ok_tr[k].append(r)
    tab_o = {k: Utr[:, rows, :].sum(1).argmax(1) for k, rows in ok_tr.items()}
    ov = Sva.obs_keys[:, -1].tolist()
    res["train_fit_current_observation_val"] = val_of(lambda r: tab_o.get(ov[r], fb))
    res["train_fit_current_observation_unseen_key_share_val"] = float(np.mean([k not in tab_o for k in ov]))
    hk_tr = defaultdict(list)
    for r, k in enumerate(I.hist_keys(Str)):
        hk_tr[k].append(r)
    tab_h = {k: Utr[:, rows, :].sum(1).argmax(1) for k, rows in hk_tr.items()}
    hv = I.hist_keys(Sva)
    res["train_fit_history_keyed_table_val"] = val_of(lambda r: tab_h.get(hv[r], fb))
    res["train_fit_history_keyed_table_unseen_key_share_val"] = float(np.mean([k not in tab_h for k in hv]))
    # selector structure (fit on training configurations only), then checked on validation
    exp, car, za, zb = explainers(S, tr)
    amb = [k for k, v in exp.items() if len(v) > 1]
    none_ = [k for k, v in exp.items() if len(v) == 0]
    chosen = {k: (v[0] if v else None) for k, v in exp.items()}
    mism = 0; tot = 0
    for (s, k), e in chosen.items():
        rows = [i for i in va if S.configs[i][0] == s]
        for i in rows:
            tot += 1
            pc = predicted_carried([e] if e else [], s, k, za[i], zb[i])
            mism += int(pc != car[i, k])
    res["selector"] = dict(script_candidate_pairs=len(exp), explained_by_training_fit_rule=len(exp) - len(none_), unexplained=len(none_),
                           ambiguous_in_training=len(amb), ambiguous_examples=[[s, int(k), exp[(s, k)]] for s, k in amb[:6]],
                           rule_counts=dict(Counter((v[0].rstrip("0123") if v else "unexplained") for v in exp.values())),
                           validation_carried_colour_mismatches=mism, validation_pairs_checked=tot,
                           note="rule set: none / za / zb / constant colour; ambiguity means more than one rule reproduces training, so the training split cannot identify the selector")
    # compositional (factor-wise) readout with perfectly decoded revealed factors, uniform prior over unrevealed colours
    uh = uhat_table(S, {k: v for k, v in exp.items()})
    def comp_choice(r):
        s = Sva.configs[r][0]
        ra, rb = rev[s]
        a_set = [KC.index(Sva.configs[r][1])] if ra else range(4)
        b_set = [KC.index(Sva.configs[r][2])] if rb else range(4)
        ev = np.mean([uh[s][:, :, a, b] for a in a_set for b in b_set], 0)         # (G, K)
        return ev.argmax(1)
    rows_rev = [r for r in range(Sva.R) if all(rev[Sva.configs[r][0]])]
    rows_unrev = [r for r in range(Sva.R) if not any(rev[Sva.configs[r][0]])]
    vc = lambda rows: float(np.mean([[Uva[g, r, comp_choice(r)[g]] for g in range(G)] for r in rows]))
    vh_choice = ova["choices"]["h"]
    vexact = lambda rows, ch: float(np.mean([[Uva[g, r, ch[g, r]] for g in range(G)] for r in rows]))
    res["compositional_readout_val"] = dict(
        value_all=vc(range(Sva.R)), value_revealed_rows=vc(rows_rev), value_unrevealed_rows=vc(rows_unrev),
        exact_history_oracle_all=fl(ova["V_h"]), exact_history_oracle_revealed_rows=vexact(rows_rev, vh_choice), exact_history_oracle_unrevealed_rows=vexact(rows_unrev, vh_choice),
        exact_current_obs_oracle_all=fl(ova["V_o"]), exact_current_obs_oracle_revealed_rows=vexact(rows_rev, ova["choices"]["o"]),
        revealed_row_share=len(rows_rev) / Sva.R,
        recovery_all=(vc(range(Sva.R)) - fl(ova["V_o"])) / (fl(ova["V_h"]) - fl(ova["V_o"])),
        recovery_revealed_rows=(vc(rows_rev) - vexact(rows_rev, ova["choices"]["o"])) / (vexact(rows_rev, vh_choice) - vexact(rows_rev, ova["choices"]["o"])),
        assumptions="revealed factor values are given exactly (perfect factor memory and decoding); selector fitted on training only; uniform prior over unrevealed colours")
    # is the factor information equal to the history information? (partition comparison on the val and train supports)
    for nm, Ssub in (("train", Str), ("val", Sva)):
        hkeys = I.hist_keys(Ssub)
        fkeys = [(c[0], c[1] if rev[c[0]][0] else None, c[2] if rev[c[0]][1] else None) for c in Ssub.configs]
        gh, gf = I.groups(hkeys), I.groups(fkeys)
        part = lambda g: {frozenset(v) for v in g.values()}
        Ux = Utr if nm == "train" else Uva
        chf, _ = I.decisions_by_info_set(Ux, fkeys, Ssub.R)
        res[f"factor_oracle_value_{nm}_support"] = fl(I.value(Ux, chf))
        res[f"factor_partition_vs_history_partition_{nm}"] = dict(history_groups=len(gh), factor_groups=len(gf), identical=part(gh) == part(gf),
                                                                  history_refines_factor=all(any(a <= b for b in part(gf)) for a in part(gh)))
    return res


# ---------------- 2. B10 objective, exact enumeration ----------------

def cond_entropy_world(lab, cells, nk):
    """Normalised conditional entropy of each of the three world targets given a partition of configurations, averaged over candidates and steps."""
    R = lab.shape[0]
    out = []
    for q in range(3):
        tot = 0.0
        for idx in cells:
            arr = lab[idx][..., q]                                    # (n, K, H)
            n = len(idx)
            p = np.stack([(arr == c).sum(0) for c in range(nk[q])], -1) / n
            with np.errstate(divide="ignore", invalid="ignore"):
                h = -np.where(p > 0, p * np.log(p), 0.0).sum(-1)
            tot += n / R * h.mean()
        out.append(tot / math.log(nk[q]))
    return out


def cond_entropy_distractor(fut, cells):
    """fut (5, H) future symbols per distractor state; uniform over the 5 states."""
    n_all = fut.shape[0]
    tot = 0.0
    for idx in cells:
        arr = fut[idx]
        p = np.stack([(arr == c).sum(0) for c in range(3)], -1) / len(idx)
        with np.errstate(divide="ignore", invalid="ignore"):
            h = -np.where(p > 0, p * np.log(p), 0.0).sum(-1)
        tot += len(idx) / n_all * h.mean()
    return tot / math.log(3)


def cells_of(keys):
    g = defaultdict(list)
    for i, k in enumerate(keys):
        g[k].append(i)
    return list(g.values())


def predictive_classes(lab, cells):
    """Number of distinct predictive distributions (over all candidates, steps and the three world targets) among the cells."""
    sigs = set()
    for idx in cells:
        n = len(idx)
        parts = [np.round(np.stack([(lab[idx][..., q] == c).sum(0) for c in range(NK[q])], -1) / n, 9) for q in range(3)]
        sigs.add(b"".join(p.tobytes() for p in parts))
    return len(sigs)


def b10_objective(S, units_idx, sym_np, name):
    Ssub = I.subset_configs(S, units_idx)
    lab = S.lab_all[units_idx]
    R, T = Ssub.R, Ssub.T
    cur_sym = sym_np[:, T]
    fut = sym_np[:, T + 1:T + 1 + HOR]
    ds_hist = [tuple(sym_np[s, :T + 1]) for s in range(sym_np.shape[0])]
    P = dict(
        state_free=(cells_of([0] * R), cells_of([0] * sym_np.shape[0])),
        current_observation=(cells_of(Ssub.obs_keys[:, -1].tolist()), cells_of(cur_sym.tolist())),
        history_world_only=(cells_of(I.hist_keys(Ssub)), cells_of([0] * sym_np.shape[0])),
        history_distractor_only=(cells_of([0] * R), cells_of(ds_hist)),
        full_history=(cells_of(I.hist_keys(Ssub)), cells_of(ds_hist)))
    res = dict(rows=R * sym_np.shape[0], configurations=R)
    h = {}
    for nm, (wc, dc) in P.items():
        w = cond_entropy_world(lab, wc, NK)
        d = cond_entropy_distractor(fut, dc)
        h[nm] = dict(carry=w[0], front_key=w[1], front_floor=w[2], distractor=d, overall=float(np.mean(w + [d])))
    res["normalised_cross_entropy_floor"] = h
    # decision-relevant slice: the carried item at the final horizon step (what the downstream readout uses)
    def final_carry(cells):
        arr_all = lab[..., HOR - 1, 0]
        tot = 0.0
        for idx in cells:
            a = arr_all[idx]; n = len(idx)
            p = np.stack([(a == c).sum(0) for c in range(NK[0])], -1) / n
            with np.errstate(divide="ignore", invalid="ignore"):
                tot += n / R * (-np.where(p > 0, p * np.log(p), 0.0).sum(-1)).mean()
        return tot / math.log(NK[0])
    res["final_step_carry_floor"] = {nm: final_carry(P[nm][0]) for nm in P}
    sf, co, hw, hd, fh = (h[k] for k in ("state_free", "current_observation", "history_world_only", "history_distractor_only", "full_history"))
    key_benefit = {q: (co[q] - fh[q]) / 4 for q in ("carry", "front_key", "front_floor")}
    res["memory_benefit_in_overall_loss_units"] = dict(
        world_memory_beyond_current_observation=dict(per_target=key_benefit, total=float(sum(key_benefit.values()))),
        distractor_memory_beyond_current_symbol=(co["distractor"] - fh["distractor"]) / 4,
        distractor_memory_over_state_free=(sf["distractor"] - fh["distractor"]) / 4,
        ratio_distractor_to_world_memory_benefit=((co["distractor"] - fh["distractor"]) / 4) / max(1e-12, sum(key_benefit.values())),
        key_colour_targets_only_carry_and_front_key=float(key_benefit["carry"] + key_benefit["front_key"]))
    wc_fh = P["full_history"][0]
    res["predictive_state_counts"] = dict(
        world_history_groups=len(wc_fh), world_predictive_classes_B10_features=predictive_classes(lab, wc_fh),
        world_predictive_classes_current_observation=predictive_classes(lab, P["current_observation"][0]),
        distractor_histories=len(set(ds_hist)), distractor_future_sequences=len({tuple(f) for f in fut.tolist()}),
        distractor_current_symbol_classes=len(set(cur_sym.tolist())))
    n_w, n_d = res["predictive_state_counts"]["world_predictive_classes_B10_features"], res["predictive_state_counts"]["distractor_future_sequences"]
    res["predictive_state_counts"]["bits_world"] = math.log2(n_w)
    res["predictive_state_counts"]["bits_distractor"] = math.log2(n_d)
    res["predictive_state_counts"]["bits_joint_upper_bound_product"] = math.log2(n_w) + math.log2(n_d)
    return res


def main():
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    man = "research/experiments/E01/m2/split_manifest.json"
    assert SP.verify_manifest(man)
    S, base, lab, units = S1.build_dev_cached()
    test_units = {tuple(u) for u in json.load(open(man))["units"]["test"]}
    assert not (set(units) & test_units)
    S.lab_all = lab
    tr = [i for i, u in enumerate(units) if SP.split_of(u) == "train"]
    va = [i for i, u in enumerate(units) if SP.split_of(u) == "val"]
    Str = I.subset_configs(S, tr)
    rev = S1.revealed_sets(Str)
    T = S.T
    sym_np = np.array([[D.symbol(S1.LIB, s, t) for t in range(T + 1 + HOR)] for s in S1.DST])
    res = dict(test_units_enumerated=0, development_units=len(set(units)), configurations=dict(train=len(tr), val=len(va)), scripts_per_unit=5, tile_combinations=4,
               note="exact enumeration on development data only; the held-out units are neither enumerated nor evaluated")
    res["coverage"] = coverage(units, tr, va, rev)
    res["decisions"] = design_controls(S, tr, va, rev)
    res["b10_objective"] = dict(train_support=b10_objective(S, tr, sym_np, "train"), val_support=b10_objective(S, va, sym_np, "val"),
                                loss="mean over the four targets of cross-entropy / ln(#classes), uniform weights, candidates uniform over the 218-candidate bank, horizon 10, distractor states uniform over 5")
    res["wall_seconds"] = round(time.time() - t0, 1)
    json.dump(res, open(f"{OUT}/design_audit_results.json", "w"), indent=1, default=str)
    print(json.dumps(res["decisions"]["compositional_readout_val"], indent=1))
    print(json.dumps(res["b10_objective"]["val_support"]["normalised_cross_entropy_floor"], indent=1))


if __name__ == "__main__":
    main()
