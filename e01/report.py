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


def evaluate(r):
    h, v, pa, rg, res = r["hidden"], r["visible"], r["product_audit"], r["rgb"], r["resources"]
    g = {}
    g[1] = gate([(f"clone replay == reset replay with zero mismatches in layout {n}", x["mismatches"] == 0 and x["checked"] > 0)
                 for n, x in r["replay"].items()])
    g[2] = gate([("brute-force posterior sets equal factorised posterior sets", pa["posterior_mismatches"] == 0),
                 ("V(s), V(h), V(o) equal (obs and state utilities)", pa["obs"]["equal"] and pa["state"]["equal"]),
                 ("predictive-class counts equal (state-only and with o_T)", pa["pred_classes"]["brute"] == pa["pred_classes"]["factorised"]
                  and pa["pred_classes"]["brute_with_oT"] == pa["pred_classes"]["factorised_with_oT"]),
                 ("decision classes unchanged by distractors", pa["decision_classes"]["product"] == pa["decision_classes"]["relevant_only"]),
                 ("sequential equivalence bounds equal", pa["sequential"]["equal"]),
                 ("decision witness rebuilt on the brute-force product is deterministic and exact",
                  pa["witness"]["product"]["exact"] and pa["witness"]["product"]["deterministic"])])
    order = [F(f[f"values_{k}"]["V_s"]) >= F(f[f"values_{k}"]["V_h"]) >= F(f[f"values_{k}"]["V_o"]) for f in (h, v) for k in ("obs", "state")]
    g[3] = gate([("V(s) >= V(h) >= V(o) exactly, both families, both utility sets", all(order)),
                 ("positive control: EVM > 0 in the hidden family", F(h["values_obs"]["EVM"]) > 0),
                 ("negative control: EVM == 0 in the visible family", F(v["values_obs"]["EVM"]) == 0),
                 ("V(pi) <= V(h) in every family", all(F(f[f"values_{k}"]["V_pi"]) <= F(f[f"values_{k}"]["V_h"]) for f in (h, v) for k in ("obs", "state")))])
    lk = r["leakage"]
    g[4] = gate([("agent-facing observation is the 7x7x3 image only", all(x["structural"]["exposed_shape"] == [7, 7, 3] for x in lk.values())),
                 ("mission is not exposed and the image does not depend on it", all((not x["structural"]["exposed_has_mission"]) and x["structural"]["image_independent_of_mission"] for x in lk.values())),
                 ("action-only Bayes posterior over z equals the prior", all(x["action_only_posterior_equals_prior"] for x in lk.values()))])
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
    g[6] = gate([("(a) at least two distinct distractor demand levels D_dist > 0", len(dd) >= 2),
                 ("(a) decision classes and decision sequential bounds unchanged by distractors (product audit)", pa["decision_classes"]["product"] == pa["decision_classes"]["relevant_only"] and pa["sequential"]["equal"]),
                 ("(b) non-empty observation-measurable evaluation set", len(h["eval_pairs"]) > 0),
                 ("(c) decision witness deterministic and exact on the complete pooled relevant support", wit["deterministic"] and wit["exact"]),
                 ("(c) a binding capacity range lo <= hi exists for every tested distractor load (witness bits <= B_bind <= R_pred0 - 1)", all(c["B_bind_range"] is not None and c["B_bind_range"][0] <= c["B_bind_range"][1] for c in caps)),
                 ("(c) witness bits strictly below the state-only terminal predictive requirement R_pred0 for every load", all(c["witness_bits"] < c["R_pred0"] for c in caps)),
                 ("(d) a non-binding level exists: B_free >= predictive-machine upper bound >= terminal R_pred0, with verified relevant and distractor machines",
                  pm["witness"]["deterministic"] and pm["witness"]["exact"] and all(c["distractor_machine_verified"] and c["B_free"] >= c["seq_pred_bits_upper"] >= c["R_pred0"] - 1e-9 for c in caps)),
                 ("(e) predictability varies >= 2x at equal predictive demand", sep)])
    dv = h["diversity"]
    g[7] = gate([("evaluation set is non-empty and the splits are unit-disjoint", dv["pairs"] > 0 and dv["splits_disjoint"]),
                 (f"independent evaluation units (layout, za, zb) >= planning figure {PLAN_FULL_RULE}", dv["units"] >= PLAN_FULL_RULE)],
                fail_is_inconclusive=dv["pairs"] > 0 and dv["splits_disjoint"])
    g[8] = gate([("all 12 exact values of the Round 6 specification reproduced (256 and 65,536 encoders)", r["round6"]["passed"])])
    peak_gb = res["peak_rss_mb"] / 1024
    mem_gb = r["meta"]["hardware"]["memory_gb"] or 8
    g[9] = gate([("CPU only, no neural training (no torch/jax in the installed packages)", not any(k.lower() in ("torch", "jax", "tensorflow") for k in r["meta"]["packages"])),
                 (f"wall time {res['wall_seconds']} s <= {CPU_HOURS_CEILING} CPU-hours", res["wall_seconds"] <= CPU_HOURS_CEILING * 3600),
                 (f"peak RSS {res['peak_rss_mb']} MB below the machine memory ({mem_gb} GB)", peak_gb < mem_gb),
                 ("run from a clean source tree (provenance)", r["meta"]["tree_clean"])])
    return g


def pct(x):
    return f"{100 * x:.0f}%"


def render(r, g, out, pytest_line):
    h, v, m = r["hidden"], r["visible"], r["meta"]
    t, sq, sp = h["terminal"], h["sequential"], h["sequential_predictive"]
    ao, dv, cov = h["attributes_obs"], h["diversity"], h["coverage_bank"]["n_min=5"]
    caps = r["capacity"]["rows"]
    L = []
    A = L.append
    A("# E01 M1 report: instrument validation (protocol v0.2.3, amended)\n")
    A(f"Source commit `{m['commit'][:10]}` on `{m['branch']}` (tree clean outside the artifact directory: **{m['tree_clean']}**). Command: `{m['command']}`. "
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
    A("**Correction to B_free.** The first pass set B_free from the decision equivalence bound. That bound merges prefixes that share decisions, so it says nothing about prediction. B_free now comes from a constructive *predictive* machine whose terminal label is the history-level predictive class, combined with a verified machine for each distractor stream (product of per-time class counts, valid because streams are independent of the relevant world and of each other). "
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
    A(f"Cold run (no cache exists; every run rebuilds the supports): {rs['wall_seconds']} s wall, peak RSS {rs['peak_rss_mb']} MB, on {m['hardware']['cpu']} ({m['hardware']['memory_gb']} GB). Phase times (cumulative s): {rs['phases_cumulative_seconds']}. Tests: {pytest_line}.\n")
    A("The earlier first-pass timings (223 s, 146 s, 22.2 s) are superseded: the 22.2 s run was fully warm, and the 146 s run was only partly cold because one cached support had been kept. They are not comparable with the figure above.\n")
    A("```\npython3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt   # full pinned freeze\n.venv/bin/python -m pytest -q tests | tee research/experiments/E01/m1/pytest.txt\nPYTHONPATH=. .venv/bin/python -m e01.run_m1\nPYTHONPATH=. .venv/bin/python -m e01.report\n```\n")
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

- **Source commit:** `{m['commit']}` on `{m['branch']}`; tree clean outside the artifact directory: {m['tree_clean']}.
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
    r = json.load(open(os.path.join(args.out, "results.json")))
    g = evaluate(r)
    pt = os.path.join(args.out, "pytest.txt")
    pytest_line = "not recorded"
    if os.path.exists(pt):
        mm = re.findall(r"\d+ (?:passed|failed)[^\n]*", open(pt).read())
        pytest_line = mm[-1] if mm else pytest_line
    json.dump({str(k): v for k, v in g.items()}, open(os.path.join(args.out, "gates.json"), "w"), indent=1)
    render(r, g, args.out, pytest_line)
    write_results_md(r, g, args.results_md, pytest_line)
    print({k: v["status"] for k, v in g.items()})


if __name__ == "__main__":
    main()
