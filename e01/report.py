"""Evaluate the nine M1 gates from results.json (explicit criteria) and render report.md, gates.json and results.md.

Usage: python -m e01.report [--out research/experiments/E01/m1] [--pytest pytest.txt]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
from fractions import Fraction

PLAN_FULL_RULE, PLAN_EQUIVALENCE, CPU_HOURS_CEILING = 619, 3426, 12


def F(x):
    return Fraction(x)


def gate(criteria, fail_is_inconclusive=False):
    ok = all(v for _, v in criteria)
    return dict(status="PASS" if ok else ("INCONCLUSIVE" if fail_is_inconclusive else "FAIL"),
                criteria=[dict(criterion=c, met=bool(v)) for c, v in criteria])


def ceil_log2(n: int) -> int:
    """Smallest integer number of bits that can index n states (exact integer arithmetic)."""
    return (int(n) - 1).bit_length() if n > 1 else 0


def evaluate(r, ledger=None):
    """Every status is computed from explicit, fail-capable criteria. `ledger` = e01.account.totals(...) for gate 9."""
    h, v, rg, res = r["hidden"], r["visible"], r["rgb"], r["resources"]
    pas = r["product_audits"]
    g = {}
    g[1] = gate([(f"production candidate path ({x['production_path']}): source state unchanged in layout {n}", x["source_state_violations"] == 0 and x["checked"] > 0 and x["production_path"] == "run_candidate")
                 for n, x in r["replay"].items()] +
                [(f"production outputs (images, features, local keys, outcome-change flags chg) equal independent reset replay in layout {n}", x["mismatches"] == 0) for n, x in r["replay"].items()])
    crit2 = []
    for pa in pas:
        tag = f"layout {pa['layout']}, m={pa['m']}"
        pm = pa["predictive_product_machine"]
        crit2 += [(f"[{tag}] brute-force posterior sets == factorised", pa["posterior_mismatches"] == 0),
                  (f"[{tag}] V(s), V(h), V(o) equal", pa["obs"]["equal"] and pa["state"]["equal"]),
                  (f"[{tag}] predictive-class counts equal (state-only and with o_T)", pa["pred_classes"]["brute"] == pa["pred_classes"]["factorised"] and pa["pred_classes"]["brute_with_oT"] == pa["pred_classes"]["factorised_with_oT"]),
                  (f"[{tag}] decision classes unchanged by distractors; sequential equivalence bounds equal", pa["decision_classes"]["product"] == pa["decision_classes"]["relevant_only"] and pa["sequential"]["equal"]),
                  (f"[{tag}] decision witness rebuilt on the brute-force product is deterministic and exact", pa["witness"]["product"]["exact"] and pa["witness"]["product"]["deterministic"]),
                  (f"[{tag}] constructed predictive product machine deterministic, exact, within rel_t x dist_t^m, terminal states == brute-force classes",
                   pm["deterministic"] and pm["exact"] and pm["within_bound"] and pm["terminal_equals_brute_force_classes"] and pm["distractor_machine_verified"])]
    crit2 += [("audit covers at least two layouts", len({pa["layout"] for pa in pas}) >= 2), ("audit covers at least one case with m > 1", any(pa["m"] > 1 for pa in pas))]
    g[2] = gate(crit2)
    order = [F(f[f"values_{k}"]["V_s"]) >= F(f[f"values_{k}"]["V_h"]) >= F(f[f"values_{k}"]["V_o"]) for f in (h, v) for k in ("obs", "state")]
    g[3] = gate([("V(s) >= V(h) >= V(o) exactly, both families, both utility sets", all(order)),
                 ("positive control: EVM > 0 in the hidden family", F(h["values_obs"]["EVM"]) > 0),
                 ("negative control: EVM == 0 in the visible family", F(v["values_obs"]["EVM"]) == 0),
                 ("V(pi) <= V(h) in every family", all(F(f[f"values_{k}"]["V_pi"]) <= F(f[f"values_{k}"]["V_h"]) for f in (h, v) for k in ("obs", "state")))])
    lk = r["leakage"]
    crit4 = []
    for fam, x in lk.items():
        st = x["structural"]
        crit4 += [(f"[{fam}] agent_observation returns a bare 7x7x3 uint8 array", st["shape_ok"]),
                  (f"[{fam}] object alphabet restricted and state channel zero (no embedded identifiers)", st["alphabet_ok"]),
                  (f"[{fam}] image unchanged by mutating mission and step count", st["view_only_ok"]),
                  (f"[{fam}] query image independent of never-seen hidden factors", st["hidden_state_ok"]),
                  (f"[{fam}] 180-degree rotated world gives identical images (no absolute direction or coordinates)", st["rotation_ok"]),
                  (f"[{fam}] action-only Bayes posterior over z equals the prior", x["action_only_posterior_equals_prior"])]
    crit4.append(("simulator offers privileged fields that are NOT exposed (direction, mission present in gen_obs, absent from the interface)",
                  all({"direction", "mission"} <= set(x["structural"]["privileged_fields_in_simulator_obs"]) for x in lk.values())))
    g[4] = gate(crit4)
    ao = h["attributes_obs"]
    g[5] = gate([("protocol §3 attribute counts reported for both families", all(k in ao and k in v["attributes_obs"] for k in ("ident_h", "ident_o", "dec_dep", "informative", "evalset", "ev_prev", "ev_ngram", "generated"))),
                 ("generated == configurations x objectives", ao["generated"] == h["R"] * 6),
                 ("coverage reported across the whole bank (three diagnostics, three n_min values)", len(h["coverage_bank"]) == 3),
                 ("bank informativeness, tie counts, evidence age, measurability reported", all(k in h for k in ("bank_informativeness", "evidence_age_hist", "measurability")) and "mean_tie_count_when_informative" in ao)])
    caps = r["capacity"]["rows"]
    dd = sorted({round(c["D_dist"], 3) for c in caps if c["D_dist"] > 0})
    pm = h["sequential_predictive"]
    wit = h["sequential"]["witness"]
    sep = any(p["high"]["predictability"] / max(p["low"]["predictability"], 1e-9) >= 2 for p in r["library_search"]["same_demand_pairs"])
    # independent integer recomputation of every capacity level from the stored per-time state counts
    def integer_checks(c):
        n_t = [a * b ** c["m"] for a, b in zip(c["rel_sizes"], c["dist_sizes"])]          # states needed at each time (exact ints)
        lower_terminal, upper_seq = ceil_log2(n_t[-1]), max(ceil_log2(n) for n in n_t)
        hi = c["B_bind_range"][1] if c["B_bind_range"] else None
        return dict(lower_terminal=lower_terminal, upper_seq=upper_seq,
                    bind_ok=hi is not None and c["witness_bits"] <= hi < lower_terminal and hi == lower_terminal - 1,
                    free_ok=c["B_free"] == max(lower_terminal, upper_seq) and c["B_free"] >= lower_terminal,
                    nonbinding_above_binding=c["B_free"] > (hi if hi is not None else 10 ** 9))
    ic = [integer_checks(c) for c in caps]
    lmax = ceil_log2(max(h["sequential"]["L"]))
    g[6] = gate([("(a) at least two distinct distractor demand levels D_dist > 0", len(dd) >= 2),
                 ("(a) decision classes and decision equivalence bounds unchanged by distractors in every product audit", all(pa["decision_classes"]["product"] == pa["decision_classes"]["relevant_only"] and pa["sequential"]["equal"] for pa in pas)),
                 ("(b) non-empty observation-measurable evaluation set", len(h["eval_pairs"]) > 0),
                 ("(c) decision witness deterministic and exact on the complete pooled relevant support", wit["deterministic"] and wit["exact"]),
                 (f"(c) decision witness cannot beat its own lower bound: witness bits {wit['bits']} >= ceil(log2 max L_t) = {lmax}", wit["bits"] >= lmax),
                 ("(c) predictive machine states per time never below the predictive lower bound (L_t <= N_t for all t)", all(l <= n for l, n in zip(pm["L"], pm["greedy"]))),
                 ("(c) predictive machine deterministic and exact on the complete pooled relevant support", pm["witness"]["deterministic"] and pm["witness"]["exact"]),
                 ("(c) integer B_bind recomputed from per-time state counts: witness bits <= B_bind_hi = ceil(log2 N_T) - 1 for every load", all(x["bind_ok"] for x in ic)),
                 ("(d) integer B_free recomputed from per-time state counts: B_free = max(ceil(log2 N_T), max_t ceil(log2 N_t)) and exceeds B_bind_hi", all(x["free_ok"] and x["nonbinding_above_binding"] for x in ic)),
                 ("(d) distractor stream machines verified (deterministic, exact) for every tested library", all(c["distractor_machine_verified"] for c in caps)),
                 ("(d) the constructed predictive PRODUCT machine is exact on each of the three brute-force product audits actually run (scope in the report table: small libraries, final steps only for m >= 2)", all(pa["predictive_product_machine"]["exact"] and pa["predictive_product_machine"]["deterministic"] and pa["predictive_product_machine"]["within_bound"] for pa in pas)),
                 ("(e) predictability varies >= 2x at equal predictive demand", sep)])
    dv = h["diversity"]
    g[7] = gate([("evaluation set is non-empty and the splits are unit-disjoint", dv["pairs"] > 0 and dv["splits_disjoint"]),
                 (f"independent evaluation units (layout, za, zb) >= planning figure {PLAN_FULL_RULE}", dv["units"] >= PLAN_FULL_RULE)],
                fail_is_inconclusive=dv["pairs"] > 0 and dv["splits_disjoint"])
    g[8] = gate([("all 12 exact values of the Round 6 specification reproduced (256 and 65,536 encoders)", r["round6"]["passed"])])
    peak_gb = res["peak_rss_mb"] / 1024
    mem_gb = r["meta"]["hardware"]["memory_gb"] or 8
    led = ledger or dict(entries=0, cpu_seconds=0, wall_seconds=0, by_category={}, prior_estimate_cpu_seconds=None, rows=[])
    cats = led["by_category"]
    prior = led["prior_estimate_cpu_seconds"]
    total_cpu_h = (led["cpu_seconds"] + (prior or 0)) / 3600
    prod = [x for x in led["rows"] if x["category"] == "production"]
    g[9] = gate([("CPU only: no torch/jax/tensorflow in the M1 environment", not any(k.lower() in ("torch", "jax", "tensorflow") for k in r["meta"]["packages"])),
                 ("ledger has a measured production (cold run) entry and a measured verification (tests) entry, all exit code 0 (the recorded status is the command's own: tests run without a shell pipeline via --output)", bool(prod) and "verification" in cats and all(x["exit_code"] == 0 for x in led["rows"]) and all(x.get("output_file") for x in led["rows"] if x["category"] == "verification")),
                 ("verification (tests) entries record a commit and a clean tree, and the test commit equals the production source commit", all(x["commit"] and x["tree_clean"] for x in led["rows"] if x["category"] == "verification") and bool(prod) and all(x["commit"] == prod[-1]["commit"] for x in led["rows"] if x["category"] == "verification")),
                 ("wall time and CPU time recorded separately (user + system) for the cold run, within 25% of each other for this single-process job", bool(prod) and 0.75 <= (prod[-1]["user_cpu_seconds"] + prod[-1]["system_cpu_seconds"]) / max(prod[-1]["wall_seconds"], 1) <= 1.25),
                 ("run_m1's internal CPU time agrees with the ledger's production entry (within 15%)", bool(prod) and abs(res["cpu_seconds"] - (prod[-1]["user_cpu_seconds"] + prod[-1]["system_cpu_seconds"])) <= 0.15 * max(res["cpu_seconds"], 1)),
                 (f"total CPU-hours (ledger + documented prior development estimate) = {total_cpu_h:.2f} <= {CPU_HOURS_CEILING}", prior is not None and total_cpu_h <= CPU_HOURS_CEILING),
                 (f"peak RSS {res['peak_rss_mb']} MB below machine memory ({mem_gb} GB)", peak_gb < mem_gb),
                 ("cold run executed from the exact source commit with a clean tree", r["meta"]["tree_clean"] and bool(prod) and prod[-1]["commit"] == r["meta"]["commit"] and prod[-1]["tree_clean"])])
    return g


def pct(x):
    return f"{100 * x:.0f}%"


def render(r, g, out, pytest_line, led=None):  # led first used for provenance below
    h, v, m = r["hidden"], r["visible"], r["meta"]
    t, sq, sp = h["terminal"], h["sequential"], h["sequential_predictive"]
    ao, dv, cov = h["attributes_obs"], h["diversity"], h["coverage_bank"]["n_min=5"]
    caps = r["capacity"]["rows"]
    L = []
    A = L.append
    A("# E01 M1 report: instrument validation (protocol v0.2.3, amended)\n")
    vrows = [x for x in (led or {}).get("rows", []) if x["category"] == "verification"] if led else []
    tc = ", ".join(sorted({x["commit"][:10] for x in vrows})) or "not recorded"
    A(f"**Provenance.** Source commit (code that produced these results; the cold run's commit): `{m['commit'][:10]}` on `{m['branch']}`, tree clean outside the artifact directory: **{m['tree_clean']}**. Test commit (the commit the test suite ran at, from the ledger): `{tc}`. Artifact commit: the later git commit that adds this directory; it changes no code. Command: `{m['command']}`. "
      f"Python {m['python']}, minigrid {m['packages'].get('minigrid')}, numpy {m['packages'].get('numpy')}; {m['hardware']['cpu']}, {m['hardware']['memory_gb']} GB, {m['hardware']['platform']}. "
      "Everything below is exact enumeration on a finite support; nothing involves a learned model. **M1 is evidence about the instrument, not about representation failure.**\n")
    A("## 1. Gate summary\n")
    names = {1: "Replay", 2: "Exact inference", 3: "Oracle consistency", 4: "Leakage", 5: "Attributes and counts", 6: "Information competition", 7: "Sample adequacy", 8: "Round 6 diagnostic", 9: "Resources"}
    A("| Gate | Status | Unmet criteria |\n|---|---|---|")
    for k in range(1, 10):
        unmet = "; ".join(c["criterion"] for c in g[k]["criteria"] if not c["met"]) or "none"
        A(f"| {k}. {names[k]} | **{g[k]['status']}** | {unmet} |")
    A("\nEvery status is computed from the explicit criteria in `gates.json` (all criteria, met or not, are listed there).\n")
    A("## 2. What changed after the first M1 review\n")
    A("The first M1 pass used one layout (144 configurations). The amendment (i) pools four hidden layouts and a fifth exploration script, (ii) adds a fourth key colour, "
      f"giving **{h['R']} relevant configurations** instead of 144, (iii) reports coverage across the whole bank, (iv) replaces the decision-oriented bound in B_free by a verified predictive machine, "
      "(v) validates the 56x56 RGB pipeline, and (vi) removes the support cache and records provenance from a clean tree. See the decision log (round 16) for the full list and the deviations.\n")
    A("### Audit hardening (round 17)\n")
    A("Four audit weaknesses found by the independent review were corrected without touching the generator, bank or population: (1) gate 1 now audits the production `run_candidate` path with a full source-state fingerprint (hash, step count, carried item, pose, grid encoding, RNG state); (2) gate 4 enforces the agent interface (one audited observation function, alphabet, mission/step invariance, hidden-factor independence, 180-degree rotation invariance); (3) gate 6 recomputes every integer capacity level from per-time state counts and requires the constructed predictive product machine to be exact on brute-force products; (4) gate 9 uses a measured ledger (wall and CPU separately, tests and development included). The brute-force product audit now covers three layout/m cases. `tests/test_hardened_gates.py` shows that each hardened gate fails on a deliberately introduced violation. Round 18 closed the five remaining review findings: gate 1 also compares the outcome-change flags `chg`; gate 4 also varies the tile-colour factors, uses several step shifts and rotation worlds; gate 9 records the test process's own exit status (no shell pipeline) and requires the test commit to equal the source commit; provenance distinguishes source, test and artifact commits; product-audit claims are narrowed to what was brute-forced (table in section 12).\n")
    A("## 3. The instrument\n")
    A("![environment](figures/environment.png)\n")
    A(f"- **World.** 7x7 MiniGrid rooms. Hidden factors z = (za, zb, zq, zt): colours of the keys in two niches (4 colours each) and of two floor tiles (2 each): 64 combinations.")
    A("- **Layouts.** A (spur 2, arms 2+2, the original), B (spur 1), C (left arm 1), D (right arm 1) change the distances, hence which candidates fetch which key, evidence ages and local views.")
    A("- **Exploration scripts** (observation-independent, part of the configuration): `ab`, `ba`, `a`, `b`, `none`. Idle padding is the no-op toggle, also used by short candidates, and each key trip includes one idle step while carrying (decision log round 16).")
    A(f"- **Candidates.** The accepted structured bank, K = {h['K']}, H = 10, unchanged. Outcome features: carried key colour (4) and end_on_red_tile; 6 measurable and 2 tile utilities.")
    A("- **Distractors.** m independent deterministic streams drawn as an overlay on far-row cells that are asserted never visible, so they cannot occlude or change dynamics.")
    A("- **Non-memory control.** Layout V keeps the keys in the query row so that o_T identifies the decision.\n")
    A("### Bank reach in each layout\n")
    A("| Layout | configurations | informative fraction | candidates that pick up some key |\n|---|---|---|---|")
    for ly, b in h["bank_by_layout"].items():
        A(f"| {ly} | {b['n_configs']} | {b['informative_fraction']:.2f} | {b['candidates_reaching_a_key']} |")
    A("\nThe bank was designed around layout A; the table shows that it still reaches keys in B, C and D. Informativeness differs, so layouts are not interchangeable.\n")
    A("## 4. Memory matters exactly where it should\n")
    A("![oracle values](figures/oracle_values.png)\n")
    ho, vo = h["values_obs"], v["values_obs"]
    A("| Family (measurable utilities) | V(o_T) | V(h_T) | V(s_T) | EVM | unavailable loss | predictive-insufficiency loss |\n|---|---|---|---|---|---|---|")
    for nm, x in (("hidden (4 layouts pooled)", ho), ("visible (control)", vo)):
        A(f"| {nm} | {x['V_o']} | {x['V_h']} | {x['V_s']} | {x['EVM']} | {x['unavailable_loss']} | {x['pred_insufficiency_loss']} |")
    A(f"\nIn the hidden family no instance is identifiable from the current observation ({ao['ident_o']} of {ao['generated']}); {ao['ident_h']} are identifiable from the history. The `none` script leaves both keys unknown, which is the unavailable loss.\n")
    A("## 5. Observation measurability and predictive insufficiency\n")
    A("![measurability](figures/measurability.png)\n")
    wm = h["measurability"]["weak_condition"]
    A(f"- Carried-key features are strictly observation-measurable for every candidate; the tile feature for {pct(h['measurability']['strict_fraction_per_feature'][4])} (hidden) and {pct(v['measurability']['strict_fraction_per_feature'][4])} (visible).")
    A(f"- The weaker joint-distribution condition holds for all tested feature sets (violations {[x['violations'] for x in wm.values()]}), so the **predictive-insufficiency loss is {ho['pred_insufficiency_loss']}** in every family. A constructed unit test shows the diagnostic does detect a loss when one exists.")
    b = r["blind_bank_diagnostic"]
    A(f"- Blind-bank diagnostic ({b['n_candidates']} candidates never revealing tile q): the weak condition fails (`weak_ok` = {b['state']['weak_ok']}), yet the value loss is still {b['state']['pred_insufficiency_loss']}. A violated condition need not cost value.\n")
    A("## 6. Information requirements and capacity witnesses\n")
    A("![requirements](figures/information_requirements.png)\n")
    A("| Quantity (hidden family, state-only readout) | Value |\n|---|---|")
    A(f"| Lossless storage H(z) | {t['H_z']:.2f} bits |")
    A(f"| Terminal decision classes R_term0 | {t['n_decision_classes']} classes = {t['R_term0']:.2f} bits |")
    A(f"| Terminal predictive classes R_pred0 (no distractors) | {t['n_pred_classes_rel']} classes = {t['R_pred0_rel']:.2f} bits |")
    A(f"| Decision memory, lower bound / constructive upper bound | {sq['R_seq_bits_interval'][0]:.2f} / {sq['R_seq_bits_interval'][1]:.2f} bits ({max(sq['L'])} / {max(sq['greedy'])} states; exact = {sq['exact']}) |")
    A(f"| Decision witness (time-indexed machine) | {sq['witness']['bits']} bits, deterministic {sq['witness']['deterministic']}, exact on all {h['R']} configurations {sq['witness']['exact']} |")
    A(f"| Protocol equivalence bound for decisions, max_t U_t | {max(sq['U_equiv'])} states = {math.log2(max(sq['U_equiv'])):.2f} bits (loose; **decisions only**) |")
    A(f"| Predictive memory, lower / constructive upper bound | {sp['R_seq_pred_bits_interval'][0]:.2f} / {sp['R_seq_pred_bits_interval'][1]:.2f} bits ({max(sp['L'])} / {max(sp['greedy'])} states) |")
    A(f"| Predictive machine | {sp['witness']['bits']} bits, deterministic {sp['witness']['deterministic']}, exact {sp['witness']['exact']} |")
    A("\n![sequential bounds](figures/sequential_bounds.png)\n")
    A("**Correction to B_free.** The first pass set B_free from the decision equivalence bound. That bound merges prefixes that share decisions, so it says nothing about prediction. B_free now comes from a constructive *predictive* machine whose terminal label is the history-level predictive class, combined with a verified machine for each distractor stream (product of per-time class counts, valid by independence of the streams from the relevant world and from each other; verified by brute force only in the three small product audits below, not for the 9-class library of the capacity table). "
      "These are statements about theoretical state machines, not about what a trained recurrent or JEPA model will learn.\n")
    A("| m | library | D_dist (bits) | R_pred0 | predictive machine, upper bound (bits) | witness bits | B_bind | B_free |\n|---|---|---|---|---|---|---|---|")
    for c in caps:
        A(f"| {c['m']} | `{c['lib'][:26]}` | {c['D_dist']:.2f} | {c['R_pred0']:.2f} | {c['seq_pred_bits_upper']:.2f} | {c['witness_bits']} | {c['B_bind_range'][0]}..{c['B_bind_range'][1]} | {c['B_free']} |")
    ls = r["library_search"]
    A(f"\nThe state-only readout is primary. With a readout that also sees o_T, D_dist is smaller (0 for the simple libraries); those numbers are kept in `results.json` under `secondary_oT_readout`. "
      f"Predictability (mean conditional entropy) equals H(S_0..S_T)/(T+1) for deterministic streams, so it is independent of predictive demand: {len(ls['same_demand_pairs'])} demand levels have libraries with different predictability.\n")
    A("![predictability vs demand](figures/distractor_predictability_vs_demand.png)\n")
    A("## 7. Coverage\n")
    A("![coverage](figures/coverage.png)\n")
    A("Counting unit: one occurrence = one exploration step of one configuration. The diagnostics are the protocol's three: local (observation, action) coverage, outcome-changing transitions, and the preliminary length-3 action n-gram proxy.\n")
    A(f"- Across the **whole bank** only {pct(cov['frac_pairs_fully_covered'])} of (configuration, candidate) pairs are fully covered by the local key (mean step coverage {pct(cov['mean_step_coverage'])}); outcome-changing transitions are covered for {pct(cov['frac_pairs_outcome_transitions_covered'])} of pairs; the 3-gram proxy holds for {pct(cov['frac_candidates_ngram_covered'])} of candidates. Results are insensitive to n_min in {{1, 5, 20}} (see `results.json`) because contexts are either absent or replicated many times.")
    A(f"- Evaluation-set membership (pairs): base {ao['base']}; + chosen candidate locally covered {ao['ev_prev']}; + outcome transitions and an optimal candidate covered (**primary rule**) {ao['evalset']}; + 3-gram proxy {ao['ev_ngram']}. The 3-gram proxy removes every instance, so it is reported as a sensitivity label, not used as a filter; candidates failing it are the large majority and are analysed separately.")
    A("- **Caveat.** The local and outcome-transition filters remove no instance here because of two generator choices made for this amendment (toggle padding shared by exploration and candidates, and an idle step while carrying). Before them, only layout A instances with unpadded candidates were in support (120 pairs in the first pass). The filters are therefore informative about the bank (most pairs uncovered), not selective on the evaluation set.")
    A("- Coverage of the oracle's chosen candidate says little about the rest of the bank: most candidates are out of support for most configurations, which is why predictions about counterfactual candidates will extrapolate.\n")
    A("## 8. Evaluation diversity (gate 7)\n")
    A("![diversity](figures/evaluation_diversity.png)\n")
    A("Declared before the analysis: for the measurable (carry) objectives the **independence unit is (layout, za, zb)**; scripts and tile factors replicate the same decision problem, objectives are correlated repeated measures, and distractor replicas are never counted. Splits assign whole units by a seeded hash; a leave-one-layout-out split holds out whole layouts.\n")
    A(f"| Count | Value |\n|---|---|\n| (configuration, objective) pairs in the evaluation set | {dv['pairs']} |\n| distinct configurations | {dv['configs']} |\n| independent units (layout, za, zb) | {dv['units']} of {dv['all_units']} |\n| distinct decision problems (unit, objective) | {dv['decision_problems']} |\n| effective units (inverse Simpson) | {dv['effective_units_inverse_simpson']:.1f} |\n| pairs per split | {dv['pairs_by_split']} |\n| units per split | {dv['units_by_split']} |\n| pairs by layout | {dv['pairs_by_layout']} |")
    A(f"\n**Exact finite-population evaluation** is complete: every configuration of the declared population is enumerated, so values and oracle comparisons on it are exact and carry no sampling error. **Statistical generalisation** beyond this population is a separate claim and is limited: {dv['units']} independent units against the planning figure of {PLAN_FULL_RULE} (full H1 rule at delta_plan = 0.10) and {PLAN_EQUIVALENCE} (equivalence). The enlargement was bounded and the targets were not forced; gate 7 is therefore {g[7]['status']}.\n")
    A("## 9. RGB distinguishability (56x56, 8 px tiles)\n")
    tl = rg = r["rgb"]
    A(f"- Our decode-and-render path equals MiniGrid's own `RGBImgPartialObsWrapper` frame on {tl['wrapper_equal']} of {tl['wrapper_checked']} sampled states without overlay.")
    A(f"- {tl['n_symbolic_images']} distinct sampled symbolic images (exploration, candidate replays, distractor overlays, all layouts) give {tl['n_rgb_images']} distinct RGB images: **{tl['collisions']} collisions**.")
    A(f"- Tile level: any two distinct visible cell encodings differ in at least {tl['tile_level']['non_agent']['min_differing_pixels']} of 64 pixels; in the agent cell (triangle drawn over the carried key) at least {tl['tile_level']['agent_cell']['min_differing_pixels']} of 64. Pixel distinctness is necessary, not sufficient, for learnability: M2 must still verify that a small encoder separates key colours in the agent cell.\n")
    A("## 10. Round 6\n")
    A("![round 6](figures/round6.png)\n")
    A("The exact enumeration reproduces every value of the specification. This is a constructed finite-state problem, not evidence about neural representations; uniform weighting remains a mandatory baseline.\n")
    A("## 11. Negative, inconclusive and limiting results\n")
    A(f"- **Gate 7 {g[7]['status']}.** {dv['units']} independent units against {PLAN_FULL_RULE}; the finite population is exact but small and replicated.")
    A("- **Coverage is thin for counterfactual candidates**; the n-gram proxy removes everything. Out-of-support candidates are labelled, not discarded.")
    A("- **Predictive insufficiency is absent in this generator** (loss 0); a learned gap would come from approximation or optimisation.")
    A("- **Theoretical capacity is not learned capacity.** B_bind and B_free describe time-indexed state machines on a finite support.")
    A("- **Protocol decision-equivalence bound is loose** and is not a predictive bound.")
    A("- **Distractor demand depends on the readout interface**; state-only is primary (owner decision).")
    A("- **Single toy family.** Deterministic dynamics, binary utilities, one candidate grammar. No claim about learned models.\n")
    A("## 12. Resources and reproducibility\n")
    rs = r["resources"]
    A(f"Cold run (no cache exists): {rs['wall_seconds']} s wall and {rs['cpu_seconds']} s CPU (user + system of this process), peak RSS {rs['peak_rss_mb']} MB, on {m['hardware']['cpu']} ({m['hardware']['memory_gb']} GB). Phase times (cumulative s): {rs['phases_cumulative_seconds']}.\n")
    if led and led["rows"]:
        A("Measured resource ledger (`ledger.jsonl`; wall and CPU time separately, whole child process tree):\n")
        A("| category | commands | wall s | CPU s | failed |\n|---|---|---|---|---|")
        for k, d in led["by_category"].items():
            A(f"| {k} | {d['n']} | {d['wall_seconds']:.0f} | {d['cpu_seconds']:.0f} | {d['failed']} |")
        pr = led["prior_estimate_cpu_seconds"]
        A(f"\nDevelopment before the ledger existed was timed by wall clock only; the documented estimate (`prior_resource_estimates.json`, upper bound {pr} CPU s, an estimate not a measurement) is added. Total including the estimate: {(led['cpu_seconds'] + (pr or 0)) / 3600:.2f} CPU-hours against the 12 CPU-hour ceiling.\n")
    A("Product-audit budgets (bounded; CPU seconds, peak memory):\n")
    A("| layout | m | relevant configs | product configs | candidates | CPU s | peak RSS MB |\n|---|---|---|---|---|---|---|")
    for pa in r["product_audits"]:
        b = pa["budget"]
        A(f"| {b['layout']} | {b['m']} | {b['n_relevant_configs']} | {b['n_product_configs']} | {b['n_candidates']} | {b['cpu_seconds']} | {b['peak_rss_mb']} |")
    A("\nProduct-audit scope (what was actually brute-forced; no claim beyond it): the factorisation and the constructed product machine are verified only for these libraries, layouts and sizes. In cases B and C the distractor factor is 1 before the last one or two time steps, so the product structure over time is exercised only at the end; all m streams in a case share one library; o_T multiplication is exercised only where the o_T distractor factor exceeds 1.\n")
    A("| layout | m | library | brute-force terminal classes | distractor class counts over t (distinct values) | first t with distractor factor > 1 | product configs |\n|---|---|---|---|---|---|---|")
    for pa in r["product_audits"]:
        pm = pa["predictive_product_machine"]
        ds = pm["distractor_sizes"]
        first = next((t for t, v in enumerate(ds) if v > 1), None)
        A(f"| {pa['layout']} | {pa['m']} | {pa['library']} | {pm['brute_force_terminal_classes']} | {sorted(set(ds))} | {first} of {len(ds) - 1} | {pa['n_product_configs']} |")
    A(f"\nTests: {pytest_line}. Earlier first-pass timings (223 s, 146 s, 22.2 s) are superseded: the 22.2 s run was fully warm and the 146 s run only partly cold.\n")
    A("```\npython3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt   # full pinned freeze\n.venv/bin/python -m e01.account --ledger research/experiments/E01/m1/ledger.jsonl --label tests --category verification --output research/experiments/E01/m1/pytest.txt -- .venv/bin/python -m pytest -q tests   # records the test process's own exit status (no pipeline)\nPYTHONPATH=. .venv/bin/python -m e01.run_m1\nPYTHONPATH=. .venv/bin/python -m e01.report\n```\n")
    A("**Known limits of the audits (reported by the independent reviews; none is a demonstrated leak in the production observation, which is `env.image()`).** Gate 4 probes the hidden key colours only at the end of the `none` script and the tile colours only outside floor-tile cells, step-count probes cover shifts up to 17 and never run the candidate phase, so a leak that appears only after a pickup, inside floor-cell colour channels, or after about 48 steps would not be detected. Gate 1's fingerprint holds attribute names, not the values of grid or carried-object attributes, and the reset replay shares `explore`, `step`, `features`, `local_key` and `agent_observation` with production, so a common-mode bug in those would pass; it samples 100 candidates per layout. The ledger is self-attested JSON (hand editing is not detected) and gate 9 does not check that the verification command is the full test suite. The product audits cover three small cases (section 12).\n")
    A("Seeds: random development bank 0, replay sample 0, library search 1, split hash seed string `e01-m1-split-v1`; every other computation is exact and deterministic. Configuration echoed in `results.json`.\n")
    with open(os.path.join(out, "report.md"), "w") as f:
        f.write("\n".join(L))


def write_results_md(r, g, path, pytest_line):
    m, res, dv = r["meta"], r["resources"], r["hidden"]["diversity"]
    rows = "\n".join(f"| {k} | {v['status']} | " + ("; ".join(c['criterion'] for c in v['criteria'] if not c['met']) or "all criteria met") + " |" for k, v in g.items())
    with open(path, "w") as f:
        f.write(f"""# E01 results

## M1 instrument validation (CPU only, no learned models), amended

Full report with figures: [`m1/report.md`](m1/report.md); raw numbers `m1/results.json`; criteria `m1/gates.json`.

- **Source commit** (the cold run's code commit): `{m['commit']}` on `{m['branch']}`; tree clean outside the artifact directory: {m['tree_clean']}. The test commit is the one recorded in the ledger (`m1/ledger.jsonl`); the artifact commit is the later git commit that adds these files.
- **Commands:** `{m['command']}`, then `python -m e01.report`; tests: {pytest_line}.
- **Dependencies:** `requirements.txt` (full freeze); Python {m['python']}.
- **Hardware / runtime:** {m['hardware']['cpu']}, {m['hardware']['memory_gb']} GB; {res['wall_seconds']} s wall, peak RSS {res['peak_rss_mb']} MB; no cache.
- **Randomness:** exact enumeration except seeded development bank (0), replay sample (0), library search (1), split hash string.
- **Status:** instrument validation only; no confirmatory claim.

| Gate | Status | Unmet criteria |
|---|---|---|
{rows}

Evaluation population: {r['hidden']['R']} configurations, {dv['pairs']} evaluation pairs, {dv['units']} independent units (planning figure {PLAN_FULL_RULE}).
""")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="research/experiments/E01/m1")
    ap.add_argument("--results-md", default="research/experiments/E01/results.md")
    args = ap.parse_args()
    from .account import totals
    r = json.load(open(os.path.join(args.out, "results.json")))
    led = totals(os.path.join(args.out, "ledger.jsonl"), os.path.join(os.path.dirname(os.path.abspath(args.out)), "prior_resource_estimates.json"))
    g = evaluate(r, led)
    pt = os.path.join(args.out, "pytest.txt")
    pytest_line = "not recorded"
    if os.path.exists(pt):
        mm = re.findall(r"\d+ (?:passed|failed)[^\n]*", open(pt).read())
        pytest_line = mm[-1] if mm else pytest_line
    json.dump({str(k): v for k, v in g.items()}, open(os.path.join(args.out, "gates.json"), "w"), indent=1)
    render(r, g, args.out, pytest_line, led)
    write_results_md(r, g, args.results_md, pytest_line)
    print({k: v["status"] for k, v in g.items()})


if __name__ == "__main__":
    main()
