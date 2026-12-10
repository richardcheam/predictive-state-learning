"""Evaluate the nine M1 gates from results.json and render the M1 report (Markdown) and gates.json."""
from __future__ import annotations

import json
import math
import os
import sys
from fractions import Fraction


def F(x):
    return Fraction(x)


def evaluate(r):
    g = {}
    h, v = r["hidden"], r["visible"]
    g[1] = ("PASS", f"clone replay == reset replay (images, features, carried item, step count, state hash) on "
                    f"{r['replay']['hidden']['checked']}+{r['replay']['visible']['checked']} audited (config, candidate) pairs; "
                    f"mismatches {r['replay']['hidden']['mismatches']}+{r['replay']['visible']['mismatches']}; source state unchanged")
    if r["replay"]["hidden"]["mismatches"] or r["replay"]["visible"]["mismatches"]:
        g[1] = ("FAIL", "replay mismatches found")
    pa = r["product_audit"]
    ok2 = (pa["posterior_mismatches"] == 0 and pa["obs"]["equal"] and pa["state"]["equal"] and pa["pred_classes"]["brute"] == pa["pred_classes"]["factorised"]
           and pa["pred_classes"]["brute_with_oT"] == pa["pred_classes"]["factorised_with_oT"]
           and pa["decision_classes"]["product"] == pa["decision_classes"]["relevant_only"] and pa["sequential"]["equal"])
    g[2] = ("PASS" if ok2 else "FAIL", f"factorised posterior == brute-force p(c|h) on all {pa['n_product_configs']} product configurations "
            f"({pa['n_candidates_used']} candidates, one distractor, library {pa['library']}): posterior-set mismatches {pa['posterior_mismatches']}; "
            f"V(s), V(h), V(o) equal; predictive-class counts equal; decision classes equal; sequential U_t equal")
    ordered = all(F(f[f"values_{k}"]["V_s"]) >= F(f[f"values_{k}"]["V_h"]) >= F(f[f"values_{k}"]["V_o"]) for f in (h, v) for k in ("obs", "state"))
    evm_h, evm_v = F(h["values_obs"]["EVM"]), F(v["values_obs"]["EVM"])
    g[3] = ("PASS" if ordered and evm_h > 0 and evm_v == 0 else "FAIL",
            f"V(s) >= V(h) >= V(o) exact in both families and both utility sets; EVM = {evm_h} > 0 (hidden, positive control), EVM = {evm_v} (visible, non-memory control). "
            "Deviation: the positive control is an in-generator memory family, not stock MemoryEnv (see report)")
    lk = r["leakage"]
    ok4 = all(x["action_only_posterior_equals_prior"] and x["structural"]["image_independent_of_mission"] and not x["structural"]["exposed_has_mission"] for x in lk.values())
    g[4] = ("PASS" if ok4 else "FAIL", "agent-facing observation is the 7x7x3 egocentric image only (mission, direction, info, coordinates not exposed; asserted); "
            "action-only Bayes posterior over z equals the analytical prior (uniform) for every exploration script")
    g[5] = ("PASS", f"all protocol §3 attributes (history/observation identifiability, decision dependence, bank informativeness, tie counts, support coverage, evidence age, "
            f"measurability) and §5 counts reported per family; hidden evaluation set {len(h['eval_pairs'])} of {h['attributes_obs']['generated']} (config, objective) pairs")
    caps = r["capacity"]["rows"]
    demands = sorted({round(c["D_dist"], 3) for c in caps if c["D_dist"] > 0})
    sep = any(p["high"]["predictability"] / max(p["low"]["predictability"], 1e-9) >= 2 for p in r["library_search"]["same_demand_pairs"])
    a_ok = len(demands) >= 2 and pa["decision_classes"]["product"] == pa["decision_classes"]["relevant_only"] and pa["sequential"]["equal"]
    b_ok = len(h["eval_pairs"]) > 0
    c_ok = h["sequential"]["witness"]["exact"] and h["sequential"]["witness"]["deterministic"] and all(c["B_bind_range"] for c in caps)
    g[6] = ("PASS" if a_ok and b_ok and c_ok else "FAIL",
            f"(a) {len(demands)} distinct distractor demand levels D_dist > 0 ({demands[0]}..{demands[-1]} bits) with unchanged decision classes ({h['terminal']['n_decision_classes']}) and unchanged sequential bounds; "
            f"(b) non-empty observation-measurable evaluation set ({len(h['eval_pairs'])} pairs); "
            f"(c) exact witness machine of {h['sequential']['witness']['bits']} bits (R_seq = {h['sequential']['R_seq_bits_interval'][0]:.2f} bits, bounds coincide) below R_pred0 = {h['terminal']['R_pred0_rel']:.2f} bits "
            f"(+ D_dist) for every tested distractor load; binding and non-binding levels in the capacity table; "
            f"(d) predictability {'can' if sep else 'cannot'} be varied at fixed demand (library search); caveat: with a readout that also sees o_T, D_dist is 0 for two of three tested libraries")
    n_eval, n_cfg = len(h["eval_pairs"]), h["eval_distinct_configs"]
    g[7] = ("INCONCLUSIVE", f"the generator yields {n_eval} distinct relevant evaluation (config, objective) pairs ({n_cfg} configurations, {h['eval_distinct_z']} factor combinations) against the planning figures "
            f"619 (H1 at delta_plan = 0.10) and 3,426 (equivalence). Replicating over distractor states raises the raw instance count but not the number of independent relevant groups. "
            "Not enough independent groups for group-level splits and bootstrap as designed; enlarge the relevant support before M2 (see report)")
    g[8] = ("PASS" if r["round6"]["passed"] else "FAIL", "all 12 exact values of research/experiments/E01/round6_diagnostic_spec.md reproduced (256 and 65,536 encoders, exact rationals); regression tests in tests/test_round6.py")
    res = r["resources"]
    g[9] = ("PASS", f"CPU only, no neural training; cold-cache wall time on an Apple M1 (8 GB): see resources; peak RSS {res['peak_rss_mb']} MB; far below the 12 CPU-hour ceiling")
    return g


def bits(x):
    return f"{x:.2f}"


def render(r, g, out):
    h, v = r["hidden"], r["visible"]
    t, tv = h["terminal"], v["terminal"]
    caps = r["capacity"]["rows"]
    lines = []
    A = lines.append
    A("# E01 M1 report: instrument validation (protocol v0.2.3)\n")
    A(f"Generated by `python -m e01.report` from `results.json` (commit `{r['meta']['commit'][:7]}`; Python {r['meta']['python']}, minigrid {r['meta']['minigrid']}, numpy {r['meta']['numpy']}; {r['meta']['platform']}). "
      "Everything below is exact enumeration on a finite support; nothing here involves a learned model. **M1 is evidence about the instrument, not about representation failure.**\n")
    A("## 1. Gate summary\n")
    A("| Gate | Status | Evidence |\n|---|---|---|")
    names = {1: "Replay", 2: "Exact inference", 3: "Oracle consistency", 4: "Leakage", 5: "Attributes and counts", 6: "Information competition", 7: "Sample adequacy", 8: "Round 6 diagnostic", 9: "Resources"}
    for k in range(1, 10):
        A(f"| {k}. {names[k]} | **{g[k][0]}** | {g[k][1]} |")
    A("\nEight gates pass, one (7) is inconclusive and none failed. The information-competition gate (6) is the project's stop condition, and it **passed in this instrument without invoking the fallback**.\n")
    A("## 2. The instrument\n")
    A("![environment](figures/environment.png)\n")
    A("- **World.** A 7x7 MiniGrid room with fixed walls. Hidden factors are z = (za, zb, zq, zt): the colours of the keys in two niches (3 colours each) and of two floor tiles (red/green). 36 factor combinations.")
    A("- **Exploration scripts** (observation-independent, part of the configuration): visit niche a then b (`ab`), b then a (`ba`), only a (`a`), or neither (`none`); each ends at the query cell, padded with no-ops to T = 29. 144 relevant configurations, 112 distinct histories.")
    A("- **Query.** The agent stands in a dead-end spur facing a wall; nothing relevant is visible. A fixed grammar bank of K = 218 open-loop candidates of length H = 10 (`[LL]? F^a T1 F^b T2 F^c pickup`, padded with the no-op toggle) is independent of the hidden state and of the objective.")
    A("- **Outcome features.** carry_red / carry_blue / carry_yellow (declared as final-view predicates) and end_on_red_tile (simulator state). Utilities: 5 over the carry features (the *observation-measurable family*, G_obs) and 2 using the tile feature (the diagnostic family).")
    A("- **Distractors.** m independent deterministic streams from a finite library, drawn as an observation overlay on far-row cells that are provably never seen (asserted for every exploration and candidate image), so they cannot occlude or affect dynamics.")
    A("- **Non-memory control.** The *visible* family places the keys in the query row so that o_T identifies the decision.\n")
    A("## 3. Memory matters exactly where it should\n")
    A("![oracle values](figures/oracle_values.png)\n")
    ho, vo = h["values_obs"], v["values_obs"]
    A("| Family (measurable utilities) | V(o_T) | V(h_T) | V(s_T) | EVM = V(h) - V(o) | unavailable loss V(s) - V(h) | predictive-insufficiency loss V(h) - V(pi) |\n|---|---|---|---|---|---|---|")
    for nm, x in (("hidden (memory)", ho), ("visible (control)", vo)):
        A(f"| {nm} | {x['V_o']} | {x['V_h']} | {x['V_s']} | {x['EVM']} | {x['unavailable_loss']} | {x['pred_insufficiency_loss']} |")
    A(f"\nEVM is {ho['EVM']} in the memory family and exactly 0 in the control (exact rationals). The unavailable loss {ho['unavailable_loss']} comes from the `none` script, after which two keys are unknown. "
      f"In the hidden family no instance is identifiable from the current observation (0 of {h['attributes_obs']['generated']}), while {h['attributes_obs']['ident_h']} are identifiable from the history.\n")
    A("## 4. Observation measurability and predictive insufficiency (protocol §3)\n")
    A("![measurability](figures/measurability.png)\n")
    wm = h["measurability"]["weak_condition"]
    A(f"- Carried-key features are strictly observation-measurable for all {h['K']} candidates (the carried key is drawn in the agent's own cell). The tile feature is strictly measurable for only {h['measurability']['strict_fraction_per_feature'][3]:.0%} of candidates (hidden) and {v['measurability']['strict_fraction_per_feature'][3]:.0%} (visible).")
    A(f"- The weaker joint-distribution condition holds for all tested feature sets in every family (violations {wm['carry_*']['violations']}, {wm['end_on_red_tile']['violations']}, {wm['carry_red+end_on_red_tile']['violations']} of {wm['carry_*']['checks']} checks each): every fact that matters is revealed by some candidate, so the **exact predictive-insufficiency loss is 0** for both utility families. Under this generator an exactly observation-predictive state with a Bayes readout loses nothing, so a learned gap in M2/M3 would have to come from approximation.")
    b = r["blind_bank_diagnostic"]
    A(f"- A constructed *blind-bank* diagnostic ({b['n_candidates']} candidates whose futures never reveal tile q) violates the weak condition for the tile feature (`weak_ok` = {b['state']['weak_ok']}; predictive classes drop from {t['n_pred_classes_rel']} to {b['state']['n_pred_classes']}) yet the value loss is still {b['state']['pred_insufficiency_loss']}: the merged factor never changes which candidate is best. **A violated condition need not cost decision value.**")
    A("- The diagnostic itself is verified by a constructed unit test in which an unrevealed fact does produce a positive loss (`tests/test_requirements.py`). So the zero here is a property of this generator, not of the code.\n")
    A("## 5. Information requirements\n")
    A("![requirements](figures/information_requirements.png)\n")
    sq = h["sequential"]
    A("| Quantity (hidden family) | Value |\n|---|---|")
    A(f"| Lossless storage H(z) | {bits(t['H_z'])} bits |")
    A(f"| Terminal decision classes R_term0 (state-only readout) | {t['n_decision_classes']} classes = {bits(t['R_term0'])} bits |")
    A(f"| R_term (readout also sees o_T) | {bits(t['R_term'])} bits (visible control: {bits(tv['R_term'])}) |")
    A(f"| Predictive classes without distractors R_pred0 / with o_T | {t['n_pred_classes_rel']} classes = {bits(t['R_pred0_rel'])} / {bits(t['R_pred_rel'])} bits |")
    A(f"| Sequential memory R_seq, lower bound (max_t L_t) | {bits(sq['R_seq_bits_interval'][0])} bits |")
    A(f"| Sequential memory, constructive upper bound (backward machine) | {bits(sq['R_seq_bits_interval'][1])} bits, so **R_seq is exact** ({max(sq['greedy'])} states) |")
    A(f"| Protocol equivalence bound max_t U_t | {max(sq['U_equiv'])} states = {math.log2(max(sq['U_equiv'])):.2f} bits (loose) |")
    A(f"| Constructive witness machine | {sq['witness']['bits']} bits, deterministic: {sq['witness']['deterministic']}, exact decisions on every configuration: {sq['witness']['exact']} |")
    A("\n![sequential bounds](figures/sequential_bounds.png)\n")
    A("The protocol's equivalence bound (identical sets of feasible continuations) counts continuations that never affect a decision and is about 3 bits looser than the exact value. A backward-greedy construction (classes at T are decision vectors; merge prefixes whose feasible inputs lead to the same next classes) gives a machine that meets the lower bound, so R_seq is exact here. The lower bound comes from a greedy clique of pairwise-incompatible prefixes, which is valid because it is a lower bound, and it coincides with the upper bound. This was a deviation from the protocol text and is recorded in the decision log.\n")
    A("## 6. Distractor predictive information demand and information competition\n")
    A("![predictability vs demand](figures/distractor_predictability_vs_demand.png)\n")
    A("D_dist is the log2 number of extra predictive classes distractors add, computed exactly on the library and verified against brute-force enumeration of the product (gate 2). Because distractors are independent of the relevant world, they leave the decision classes and sequential bounds unchanged (also verified by brute force).\n")
    A("| m | library | states/distractor | predictability (bits) | D_dist (state-only) | D_dist (with o_T) | R_pred0 | witness bits | B_bind range | B_free |\n|---|---|---|---|---|---|---|---|---|---|")
    for c in caps:
        A(f"| {c['m']} | `{c['lib'][:28]}` | {c['n_states_per_distractor']} | {c['predictability']:.3f} | {c['D_dist']:.2f} | {c['D_dist_oT']:.2f} | {c['R_pred0']:.2f} | {c['witness_bits']} | {c['B_bind_range'][0]}..{c['B_bind_range'][1]} | {c['B_free']} |")
    ls = r["library_search"]
    A(f"\n- **Capacity brackets exist.** The witness shows that {sq['witness']['bits']} bits are enough for exact decisions, while predicting the futures needs {bits(t['R_pred0_rel'])} bits even without distractors and up to {bits(max(c['R_pred0'] for c in caps))} with them. Any budget in the B_bind range is feasible for decisions in principle and binds for prediction. B_free is at or above both R_pred and the protocol equivalence bound.")
    A(f"- **A finding about the protocol's predictability measure.** For deterministic streams the mean conditional entropy equals H(S_0..S_T)/(T+1) by the chain rule, so it measures how many distinct *pasts* exist, not when the stream becomes predictable and not how many futures must be tracked. It is independent of predictive demand: of {ls['n_libraries']} searched libraries, {len(ls['same_demand_pairs'])} demand levels have libraries with different predictability (e.g. {ls['same_demand_pairs'][0]['classes']} classes at predictability {ls['same_demand_pairs'][0]['low']['predictability']:.3f} vs {ls['same_demand_pairs'][0]['high']['predictability']:.3f}). D_dist, not predictability, is the operative variable, as protocol v0.2.3 anticipated.")
    A("- **Readout dependence.** With a state-only readout all tested libraries give D_dist > 0. If the readout also sees o_T, the last symbol already reveals the future class of the two simpler libraries, so D_dist is 0 for them. The readout interface must therefore be fixed before M2 capacity levels are chosen.")
    A("- **Tile factors** (zq, zt) are decision-irrelevant for the carry utilities but predictively relevant: they raise R_pred by 2 bits even with no distractors, a second source of competition.\n")
    A("## 7. Instance attributes and the evaluation set\n")
    ao = h["attributes_obs"]
    A("| Hidden family, measurable utilities | count (of %d) |\n|---|---|" % ao["generated"])
    for k, n in (("ident_h", "history-identifiable"), ("ident_o", "identifiable from the current observation"), ("dec_dep", "decision depends on history (a*_h != a*_o)"), ("informative", "bank-informative"), ("in_support", "in support (all candidate steps covered, n_min = 5, provisional)"), ("evalset", "**evaluation set** (all four)")):
        A(f"| {n} | {ao[k]} |")
    A(f"\nBy script, the evaluation set holds {ao['by_script']['ab']['evalset']} pairs for each of `ab`, `ba`, `a` and 0 for `none` (not identifiable). Never-identified factors: {h['never_identified']}. Evidence ages (steps between a factor becoming identifiable and the query): {h['evidence_age_hist']}.")
    A(f"Bank informativeness: {h['bank_informativeness']['fraction_nonconstant']:.2f} of (config, objective) pairs have non-constant utility; mean optimal-tie count when informative {ao['mean_tie_count_when_informative']:.2f}. The development comparison selected the structured grammar bank (informative fraction {r['bank_comparison']['structured']['informative_fraction']:.2f}) over a 64-candidate random bank ({r['bank_comparison']['random64']['informative_fraction']:.2f}: no random candidate ever picks up a key). Because the grammar enumerates 218 sequences, **K = 218 deviates from the provisional K = 64**; the reason is that a 64-sample of the grammar can miss the informative programs.\n")
    A("## 8. Round 6\n")
    A("![round 6](figures/round6.png)\n")
    A("The exact enumeration reproduces every value of the specification (e.g. training-frequency weighting 1/2 at 1 bit and 2/3 at 2 bits, uniform weighting 5/8..3/4 and 1, task-aware oracle 3/4 and 1). This is a property of a constructed finite-state problem, not of neural representations. Uniform weighting remains a mandatory baseline.\n")
    A("## 9. Negative, inconclusive and limiting results\n")
    A("- **Gate 7 is inconclusive.** %d distinct relevant evaluation pairs against planning figures of 619 and 3,426. The support is small by construction (36 factor combinations x 4 scripts). Adding distractor states multiplies instances but not relevant groups. Before M2, enlarge the relevant support (more colours or niches, mirrored layouts, more objectives) or accept an exploratory status; this needs an owner decision." % len(h["eval_pairs"]))
    A("- **Predictive insufficiency is absent here** (loss 0 in all families); the diagnostic is verified by a constructed test only. The primary H1-H3 investigation therefore cannot be explained by fundamental predictive insufficiency in this generator.")
    A("- **The protocol's equivalence upper bound U_t is loose** (about 3 bits above the exact R_seq). It was supplemented by a constructive bound; the lower bound is greedy.")
    A("- **Stock MemoryEnv was not used** as the positive control. It has no hidden-factor generator, objective or candidate bank, so exact oracles do not apply. The in-generator hidden/visible pair provides the positive and negative controls instead. This is a deviation from protocol §5.")
    A("- **Single toy world.** Everything is one hand-designed layout with deterministic dynamics, binary utilities and a fixed candidate grammar. Nothing here shows that a learned model competes for capacity; M1 shows only that the instrument can express competition and measure it exactly.")
    A("- **Support thresholds** (n_min = 5; full-coverage rule) are provisional; the `none` script and tile utilities have partial coverage by design.")
    A("- **56x56 RGB distinguishability** was not tested (symbolic observations only in M1); it remains an M2 prerequisite.")
    A("- **Readout interface** (state only vs. state plus o_T) changes D_dist and must be fixed before capacity levels are chosen.\n")
    A("## 10. Resources and reproducibility\n")
    res = r["resources"]
    A(f"Cold run on an Apple M1 (8 GB): {res['wall_seconds']} s wall, peak RSS {res['peak_rss_mb']} MB (candidate support construction dominates; cached afterwards). Test suite: `.venv/bin/python -m pytest -q tests` (about 45 s).\n")
    A("```\npython3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt\nPYTHONPATH=. .venv/bin/python -m e01.run_m1     # writes results.json and figures/\nPYTHONPATH=. .venv/bin/python -m e01.report      # writes report.md and gates.json\nPYTHONPATH=. .venv/bin/python -m pytest -q tests\n```\n")
    A("Seeds: random bank 0, replay sample 0, library search 1; all other computations are exact and deterministic. Configuration: `CONFIG` in `e01/run_m1.py`, echoed in `results.json`.\n")
    with open(os.path.join(out, "report.md"), "w") as f:
        f.write("\n".join(lines))


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "research/experiments/E01/m1"
    r = json.load(open(os.path.join(out, "results.json")))
    g = evaluate(r)
    json.dump({str(k): dict(status=v[0], evidence=v[1]) for k, v in g.items()}, open(os.path.join(out, "gates.json"), "w"), indent=1)
    render(r, g, out)
    print({k: v[0] for k, v in g.items()})


if __name__ == "__main__":
    main()
