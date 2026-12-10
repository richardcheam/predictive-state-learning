"""Run all M1 computations and write results.json and figures.

Usage: python -m e01.run_m1 [--out research/experiments/E01/m1]
Deterministic: every enumeration is exact; the only randomness is the seeded random bank (seed 0), the seeded replay
audit sample (seed 0) and the seeded library search (seed 1).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import platform
import resource
import subprocess
import sys
import time
from fractions import Fraction

import numpy as np

from . import analysis as A
from . import checks as C
from . import distractors as D
from . import inference as I
from . import plots as P
from . import round6
from . import world as W

CONFIG = dict(H=W.H, bank="structured grammar (full enumeration)", random_bank=dict(k=64, seed=0), replay_n=100,
              replay_seed=0, library_search=dict(n=3000, seed=1), n_min=A.N_MIN, m_values=[1, 2, 3],
              planning=dict(delta_min=0.05, delta_plan=0.10, n_full_rule_80=619, n_equivalence_80=3426))


def jsonable(x):
    if isinstance(x, Fraction):
        return str(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    return x


def cached_support(layout, bank, tag, cache_dir):
    path = os.path.join(cache_dir, f"{tag}.pkl")
    if os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f)
    S = I.build_support(layout, bank)
    os.makedirs(cache_dir, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(S, f)
    return S


def family_analysis(S, name):
    out = {"layout": name, "T": S.T, "R": S.R, "K": S.K, "scripts": list(S.scripts)}
    fam = {}
    for uname, uts in (("obs", I.UTILITIES_OBS), ("state", I.UTILITIES_STATE)):
        U = I.utility_tables(S, uts)
        o = I.oracles(S, U)
        fam[uname] = dict(U=U, o=o)
        out[f"values_{uname}"] = {k: o[k] for k in ("V_s", "V_h", "V_o", "V_pi", "EVM", "unavailable_loss", "pred_insufficiency_loss")}
    Uo, oo = fam["obs"]["U"], fam["obs"]["o"]
    tr = I.terminal_requirements(S, Uo, oo)
    out["terminal"] = tr
    _, dec = I.decisions_by_info_set(Uo, oo["hist_keys"], S.R)
    dc = [dec[k] for k in oo["hist_keys"]]
    sb = I.sequential_bounds(S, dc)
    cl = I.greedy_machine(S, dc)
    wit = I.build_witness(S, sb, dc, cl)
    greedy_sizes = [len(set(c.values())) for c in cl]
    out["sequential"] = dict(L=sb["L"], L_exact=all(sb["L_exact"]), U_equiv=sb["U"], greedy=greedy_sizes, witness=wit,
                             R_seq_bits_interval=[math.log2(max(sb["L"])), math.log2(max(greedy_sizes))],
                             exact=max(sb["L"]) == max(greedy_sizes))
    # measurability
    strict = I.strict_measurability(S)
    hk, pk = oo["hist_keys"], oo["pred_keys"]
    out["measurability"] = dict(
        strict_fraction_per_feature=strict.mean(axis=0).tolist(),
        weak_condition={nm: dict(zip(("holds", "violations", "checks"), I.weak_measurability(S, idx, pk, hk)))
                        for nm, idx in (("carry_*", [0, 1, 2]), ("end_on_red_tile", [3]), ("carry_red+end_on_red_tile", [0, 3]))})
    # attributes (observation-measurable family) and diagnostic family
    rows = A.instance_attributes(S, Uo, oo, list(I.UTILITIES_OBS))
    out["attributes_obs"] = A.attribute_counts(rows)
    rows_s = A.instance_attributes(S, fam["state"]["U"], fam["state"]["o"], list(I.UTILITIES_STATE))
    out["attributes_state"] = A.attribute_counts(rows_s)
    out["eval_pairs"] = [(r["r"], r["g"]) for r in rows if r["evalset"]]
    out["eval_distinct_configs"] = len({r for r, g in out["eval_pairs"]})
    out["eval_distinct_z"] = len({S.configs[r][1:] for r, g in out["eval_pairs"]})
    ages = A.evidence_age(S)
    out["evidence_age_hist"] = {f: dict(zip(*np.unique([a for a in v if a is not None], return_counts=True))) for f, v in ages.items()}
    out["never_identified"] = {f: sum(a is None for a in v) for f, v in ages.items()}
    # bank informativeness on the obs family
    inf = np.array([[Uo[g, r].max() > Uo[g, r].min() for g in range(Uo.shape[0])] for r in range(S.R)])
    out["bank_informativeness"] = dict(fraction_nonconstant=float(inf.mean()),
                                       distinct_outcome_vectors=int(len({tuple(y) for y in S.Y.reshape(-1, 4)})))
    return out, fam, sb, greedy_sizes


def blind_bank_diagnostic(S):
    """Diagnostic bank: only candidates whose future observations never depend on tile q (constructed to expose predictive
    insufficiency; not a goal-independent bank for H1-H3)."""
    zq_pairs = {}
    for r, (n, za, zb, zq, zt) in enumerate(S.configs):
        zq_pairs.setdefault((n, za, zb, zt), []).append(r)
    cols = [a for a in range(S.K) if all(len(set(S.fut[idx, a].tolist())) == 1 for idx in zq_pairs.values())]
    Sb = I.subset_bank(S, cols)
    res = {"n_candidates": len(cols)}
    for uname, uts in (("obs", I.UTILITIES_OBS), ("state", I.UTILITIES_STATE)):
        U = I.utility_tables(Sb, uts)
        o = I.oracles(Sb, U)
        res[uname] = {k: o[k] for k in ("V_s", "V_h", "V_o", "V_pi", "EVM", "pred_insufficiency_loss")}
        res[uname]["n_pred_classes"] = I.terminal_requirements(Sb, U, o)["n_pred_classes_rel"]
        res[uname]["weak_ok"] = I.weak_measurability(Sb, [3], o["pred_keys"], o["hist_keys"])[0] if uname == "state" else None
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="research/experiments/E01/m1")
    args = ap.parse_args()
    out = args.out
    os.makedirs(os.path.join(out, "figures"), exist_ok=True)
    cache = os.path.join(out, ".cache")
    t0 = time.time()
    phases = {}
    res = {"config": CONFIG}
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    import gymnasium, minigrid
    res["meta"] = dict(commit=commit, command="python -m e01.run_m1", python=sys.version.split()[0], numpy=np.__version__,
                       minigrid=minigrid.__version__, gymnasium=gymnasium.__version__, platform=platform.platform(),
                       machine=platform.machine())

    def tick(name):
        phases[name] = round(time.time() - t0, 1)

    # ---- Round 6
    r1, n1 = round6.run(1)
    r2, n2 = round6.run(2)
    r6_ok = all((r["max_objective"], r["n_optimal"], r["d_min"], r["d_max"]) == round6.EXPECTED[(b, nm)]
                for b, rr in ((1, r1), (2, r2)) for nm, r in rr.items()) and (n1, n2) == (256, 65536)
    res["round6"] = dict(passed=r6_ok, encoders=[n1, n2], results={f"B{b}": rr for b, rr in ((1, r1), (2, r2))})
    P.round6_figure(os.path.join(out, "figures", "round6.png"), r1, r2)
    tick("round6")

    # ---- supports
    bank_s = W.structured_bank()
    bank_r = W.random_bank(**CONFIG["random_bank"])
    S_h = cached_support(W.HIDDEN, bank_s, "hidden_structured", cache)
    S_v = cached_support(W.VISIBLE, bank_s, "visible_structured", cache)
    S_hr = cached_support(W.HIDDEN, bank_r, "hidden_random64", cache)
    tick("supports")

    # ---- development comparison of candidate banks (criterion declared before comparing:
    #      choose the bank with the larger fraction of (config, objective) pairs with non-constant utility; require >= 0.5)
    Uo_r = I.utility_tables(S_hr, I.UTILITIES_OBS)
    Uo_s = I.utility_tables(S_h, I.UTILITIES_OBS)
    inf = lambda U: float(np.mean([[U[g, r].max() > U[g, r].min() for g in range(U.shape[0])] for r in range(U.shape[1])]))
    res["bank_comparison"] = dict(
        criterion="max fraction of (config, objective) pairs with non-constant utility across the bank; require >= 0.5",
        random64=dict(K=S_hr.K, informative_fraction=inf(Uo_r), distinct_outcome_vectors=len({tuple(y) for y in S_hr.Y.reshape(-1, 4)})),
        structured=dict(K=S_h.K, informative_fraction=inf(Uo_s), distinct_outcome_vectors=len({tuple(y) for y in S_h.Y.reshape(-1, 4)})))
    res["bank_comparison"]["selected"] = "structured" if inf(Uo_s) >= inf(Uo_r) and inf(Uo_s) >= 0.5 else "none"

    # ---- family analyses
    ana_h, fam_h, sb_h, gr_h = family_analysis(S_h, "hidden")
    ana_v, fam_v, sb_v, gr_v = family_analysis(S_v, "visible")
    res["hidden"], res["visible"] = ana_h, ana_v
    tick("families")
    res["blind_bank_diagnostic"] = blind_bank_diagnostic(S_h)
    res["random64_hidden_obs_values"] = {k: fam for k, fam in
                                         {kk: vv for kk, vv in I.oracles(S_hr, Uo_r).items() if kk in ("V_s", "V_h", "V_o", "EVM")}.items()}
    tick("diagnostics")

    # ---- audits
    res["replay"] = {nm: C.replay_audit(L, bank_s, list(L.paths), n=CONFIG["replay_n"], seed=CONFIG["replay_seed"])
                     for nm, L in W.LAYOUTS.items()}
    res["leakage"] = {nm: C.leakage_audit(S) for nm, S in (("hidden", S_h), ("visible", S_v))}
    informative = [a for a in range(S_h.K) if S_h.Y[:, a, :3].any()]
    others = [a for a in range(S_h.K) if a not in informative]
    cols = sorted(informative[:14] + others[:: max(1, len(others) // 14)][:14])
    tiny_lib = (("cyc", (0, 1), 2), ("end", (2, 2, 1), 1))
    res["product_audit"] = C.product_audit(W.HIDDEN, bank_s, cols, tiny_lib, m=1)
    res["product_audit"]["n_candidates_used"] = len(cols)
    res["product_audit"]["library"] = A.lib_label(tiny_lib)
    tick("audits")

    # ---- distractors and capacity
    T = S_h.T
    rows = A.search_libraries(T, W.H, **CONFIG["library_search"])
    same_demand, same_pred = A.pick_pairs(rows)
    res["library_search"] = dict(n_libraries=len(rows), same_demand_pairs=[
        dict(classes=n, low=dict(lib=A.lib_label(lo["lib"]), predictability=lo["predictability"]),
             high=dict(lib=A.lib_label(hi["lib"]), predictability=hi["predictability"])) for n, lo, hi in same_demand],
        same_predictability_pairs=[dict(predictability=p, low_demand=dict(lib=A.lib_label(lo["lib"]), classes=lo["classes"]),
                                        high_demand=dict(lib=A.lib_label(hi["lib"]), classes=hi["classes"])) for p, lo, hi in same_pred])
    stats = dict(R_pred0_rel=ana_h["terminal"]["R_pred0_rel"], R_pred_rel=ana_h["terminal"]["R_pred_rel"],
                 R_term0=ana_h["terminal"]["R_term0"], R_term=ana_h["terminal"]["R_term"],
                 witness_bits=ana_h["sequential"]["witness"]["bits"], U_equiv=ana_h["sequential"]["U_equiv"])
    # representative libraries: pick, among equal-demand pairs, the pair with the largest predictability ratio, plus a high-demand lib
    best = max(same_demand, key=lambda x: x[2]["predictability"] / max(x[1]["predictability"], 1e-9))
    hi_dem = max(rows, key=lambda r: r["classes"])
    lib_fast, lib_slow, lib_big = best[1]["lib"], best[2]["lib"], hi_dem["lib"]  # fast/slow = low/high stream entropy at equal demand
    caps = []
    for lib in (lib_fast, lib_slow, lib_big):
        for m in CONFIG["m_values"]:
            caps.append(A.capacity_row(stats, lib, m, T))
    res["capacity"] = dict(libraries=dict(low_stream_entropy=A.lib_label(lib_fast), high_stream_entropy=A.lib_label(lib_slow), high_demand=A.lib_label(lib_big)), rows=caps)
    tick("distractors")

    # ---- figures
    P.env_figure(os.path.join(out, "figures", "environment.png"), lib_slow)
    P.bits_figure(os.path.join(out, "figures", "information_requirements.png"),
                  dict(H_z=ana_h["terminal"]["H_z"], R_term0=ana_h["terminal"]["R_term0"], witness_bits=stats["witness_bits"]),
                  [r for r in caps if r["lib"] == A.lib_label(lib_slow)] + [r for r in caps if r["lib"] == A.lib_label(lib_big)][-1:])
    P.seq_figure(os.path.join(out, "figures", "sequential_bounds.png"),
                 [("hidden family", dict(L=sb_h["L"], U=sb_h["U"]), gr_h), ("visible control", dict(L=sb_v["L"], U=sb_v["U"]), gr_v)])
    P.dist_figure(os.path.join(out, "figures", "distractor_predictability_vs_demand.png"), rows, same_demand)
    P.values_figure(os.path.join(out, "figures", "oracle_values.png"),
                    {"hidden\n(measurable utilities)": ana_h["values_obs"], "visible control\n(measurable utilities)": ana_v["values_obs"],
                     "hidden\n(tile utilities)": ana_h["values_state"], "visible control\n(tile utilities)": ana_v["values_state"]})
    P.measurability_figure(os.path.join(out, "figures", "measurability.png"),
                           {"hidden": ana_h["measurability"]["strict_fraction_per_feature"],
                            "visible": ana_v["measurability"]["strict_fraction_per_feature"]})
    tick("figures")

    res["resources"] = dict(wall_seconds=round(time.time() - t0, 1), phases_cumulative_seconds=phases,
                            peak_rss_mb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20, 1),
                            note="support construction is cached in .cache; the first (cold) run is slower")
    with open(os.path.join(out, "results.json"), "w") as f:
        json.dump(jsonable(res), f, indent=1)
    print(json.dumps(jsonable(res["resources"])))


if __name__ == "__main__":
    main()
