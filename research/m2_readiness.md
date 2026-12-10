# M2 readiness assessment

Date: 2026-12-10. Status: **assessment and proposal only. Nothing here is implemented or authorised.** No neural training, new architecture or loss, generator change, held-out access or paid compute is requested by this document. All thresholds marked *provisional* are design defaults to be revised on development evidence and locked before any confirmatory data are touched.

Evidence base: M1 report (`research/experiments/E01/m1/report.md`, results from source commit `3f397be`), independent verification of PR #3 head `e5056b2` (verdict: verified with minor corrections), full-text comparisons in `research/literature_review.md`, protocol v0.2.3 §4, §8.

## 1. Verdict

**Not ready to start M2; ready to ask for approval of a bounded, development-only pilot once the items in section 2 are settled.** No scientific blocker was found. The blockers are (a) owner approval of this design, (b) hardening of four weak M1 audit criteria found by the independent review, (c) an encoder-distinguishability check that itself needs a small supervised training and therefore separate approval, and (d) a hardware profile. Statistical claims remain exploratory (owner decision, gate 7).

## 2. Prerequisites and open risks

| # | Item | Type | Status |
|---|---|---|---|
| P1 | Full-text LRC-JEPA and MEMAUDIT review | Protocol §8.6 | **Done** (HTML level; some appendices summarised; see literature register). |
| P2 | Readout interface | Owner decision | **Fixed: state-only primary** (state plus o_T demoted to secondary and reported). |
| P3 | Harden four M1 audit criteria found by the independent review: (i) source-state preservation must audit the production candidate path, not a private copy; (ii) leakage gate must assert absence of direction, coordinates, object IDs and `info`, and its mission check must be able to fail; (iii) the `B_free >= upper` clause is a tautology; (iv) resource gate must account for test and development CPU time. Also brute-force the predictive-machine product for m > 1 and a second layout. | Verification debt | **Open.** Expected to change no result; needs one 18-minute cold rerun and a new verification; requires owner approval because it changes the verified head. |
| P4 | Encoder distinguishability (section 8) | Protocol §2 | **Open.** Pixel-level check done in M1 (0 collisions, at least 8 of 64 pixels in the agent cell); learnability is not yet shown. |
| P5 | Hardware verification and profiling | Round 9 | **Open.** One timed profiling run before any budget is committed. |
| P6 | Held-out split sealing | Integrity | **Open.** Split rule exists (`analysis.eval_diversity`, hash seed `e01-m1-split-v1`); the manifest must be frozen and hashed before the pilot. |
| R1 | Statistical power | Risk | 56 independent units against 619 planned. A single-sample test with worst-case variance 0.25 detects only about 0.19 in normalised regret at 80% power (2.8 x 0.5 / sqrt(56)); Delta_min = 0.05 is out of reach and equivalence at margin 0.05 is far out of reach. Paired within-unit comparisons will do better; the development variance decides how much. |
| R2 | Coverage is thin for counterfactual candidates | Risk | 0.9% of (configuration, candidate) pairs fully covered; the 3-gram proxy removes everything; the filters are non-selective on the evaluation set only because of two documented generator choices. Counterfactual-prediction results must be reported stratified by coverage, never pooled. |
| R3 | Predictive insufficiency is 0 | Risk | Any learned gap must come from approximation, data, coverage, weighting or optimisation; M2 cannot attribute a gap to missing information. |
| R4 | Theory is not learned capacity | Risk | B_bind (m = 1: 6 to 9 bits) and B_free (10 bits) describe time-indexed machines. A time-invariant recurrent net may need more; B10 and B11 measure this. |

## 3. Balanced prediction weighting (protocol §8.4)

Prediction loss over target components j (a component = one cell of one future observation, for one candidate and one horizon step, or one auxiliary head): L = sum_j w_j l_j.

- **Uniform (mandatory baseline B4-u0):** w_j equal. Round 6 shows uniform weighting is a baseline, not a contribution.
- **Balanced, objective-free (primary B4):** w_j proportional to 1 / max(H_j, h_min), where H_j is the empirical marginal entropy of target component j (in bits) estimated on the **training exploration data only**, then normalised to sum to one; h_min = 0.05 bits (provisional). Rationale: slowly changing or rare cells (keys, carried item) are not drowned by many cells that carry high entropy but little decision content, and no privileged identity of relevant cells is used.
- **Privileged variant (B4-p):** weights from the true relevant-cell mask. Labelled privileged in every table and figure; cannot support an objective-free claim.
- Sensitivity: report h_min in {0.01, 0.05, 0.2} and inverse-variance in place of inverse-entropy.

## 4. Fair tuning budgets (protocol §8.5)

- Search space per method family: the same number of configurations, N_cfg = 12 (provisional), drawn by seeded random search from a family-specific space of equal size (learning rate, weight decay, hidden width, loss weights, quantiser temperature as applicable). H3 controls and B10/B11 get the same budget.
- Tuning on the development training units only, selection by validation regret on validation units, seeds fixed (tuning uses 2 seeds, final reporting 5 seeds, provisional).
- Equal wall-clock cap per tuning run and equal epochs or gradient steps cap per method family; the full search log (configuration, seed, validation regret, runtime) is saved and reported, including failed and diverged runs.
- Selection metric and tie rule are declared before the first run.
- Readout-probe capacity and data are tuned separately with their own equal budget and reported separately.

## 5. Diagnostics separating representation failure from counterfactual-prediction failure

The M1 instrument allows an exact decomposition because the value of the best decision from any partition of configurations is computable on the finite support.

1. **State-content (representation) test.** Group configurations by the learned quantised code at query time; compute the exact Bayes value V_code of the best decision per code (exact, finite support). **Representation loss = V(h) - V_code** (information about the decision that the state does not hold). **Readout loss = V_code - V_learned-readout.** The unavailable loss V(s) - V(h) is already separated by M1.
2. **Counterfactual-prediction test.** For states that pass test 1 (V_code equals V(h) up to a declared tolerance), measure outcome-feature prediction error on candidates, stratified by coverage class (fully covered, partially covered, uncovered; outcome transitions covered or not). Failure confined to uncovered strata is a counterfactual-extrapolation failure, not a representation failure.
3. **State-substitution intervention.** Replace the query-time state of configuration r by the state of r' with the same exact decision class; the readout's decision must not change, otherwise the readout uses information outside the state (leak or shortcut). Replace with a different decision class; the decision must change as the oracle predicts.
4. **Probe sample-efficiency curves** for (za, zb) and for the decision class, with random-label control probes (protocol §8).
5. **Code-usage audit:** the number of distinct codes actually used on the support, against 2^B (section 7).
6. Report B11 (privileged supervision at B_bind) beside these: if B11 also fails test 2 on uncovered strata, the failure is counterfactual extrapolation of the architecture, not of the objective-free objective.

## 6. B10 and B11 specifications (protocol §8)

- **B10 (architecture-matched high-capacity control).** Same encoder and recurrent core, persistent-state budget at B_free (m-specific; m = 1: 10 bits, state-only readout), same objective, tuning budget and data as the compact model; also a full-history variant (B5-type) for the persistent-versus-history contrast. Regret is not assumed zero.
- **B11 (budget-matched privileged-supervision diagnostic).** Same architecture at B_bind (m = 1: 6 to 9 bits), supervised on the exact decision class (63 classes) and, separately, on the factors (za, zb); labelled privileged in every table and figure; it tests whether a learned model of this architecture can use B_bind for good decisions at all, complementing the M1 constructive witness.
- Both use the same readout interface (state-only), the same quantiser and the same unit-level splits.

## 7. Quantised capacity enforcement and leakage prevention

**Capacity.** The persistent state is d dimensions, each quantised to L levels (finite scalar quantisation with straight-through gradients), giving B = d log2 L bits; budgets are integers drawn from the M1 table. The quantiser is applied at **every** recurrent step; the quantised vector is the only carrier between steps. Checks, run on every trained model: (i) enumerate distinct codes on the full support; require at most 2^B and report the number; (ii) perturbation within a quantisation bin leaves all outputs identical; (iii) no hidden buffers, skip connections or time-index inputs bypass the quantiser (architecture audit plus a gradient-flow test); (iv) a quantiser sensitivity analysis (alternative d and L at equal B), as MemAudit's cost-model sensitivity suggests.

**Leakage prevention.** (i) Encoder input is the egocentric 56x56 RGB frame only; mission, direction, coordinates, object IDs and `info` are excluded and asserted in tests (M1 gate 4 hardened per P3). (ii) The candidate bank and exploration scripts are independent of z (M1 verified: action-only posterior equals the prior). Action history reveals layout and script identity by design. (iii) Unit-disjoint splits by seeded hash; the test manifest is hashed and frozen before any run; test labels are produced only by a command that requires an explicit confirmatory flag and is not invoked in the pilot. (iv) Training data contain no candidate replays from validation or test units. (v) Readout-training data are drawn from training units only; auxiliary targets are listed per method with their overlap with outcome features. (vi) Tuning never sees test units.

## 8. Encoder distinguishability checks (pre-pilot gate E0)

Needed because M1 showed only pixel distinctness. Using the M2 encoder architecture, small supervised classifiers (this is neural training, so it needs separate approval) must reach, on validation units, at least 0.99 balanced accuracy (provisional) for: carried key colour in the agent cell (4 classes), key colour in the front cell (4), floor tile colour in the front cell (2), distractor symbol per far-row cell (3), with sample-efficiency curves. If the agent cell fails, the instrument is not usable for the observation-measurable family at 56x56 and a documented fallback (symbolic observation, or a larger tile size) must be agreed before any pilot.

## 9. Bounded development-only pilot and hardware budget

- **Scope.** Development units only (training and validation; test sealed), hidden family, m = 1 distractor library, state-only readout. Methods: B4-u0 (uniform), B4 (balanced), observation-predictive GRU, self-predictive baseline with anti-collapse, B10, B11, and the privileged variant B4-p labelled as such. Budgets: B in {6, 8, 10, 12} bits (two inside B_bind, one at the edge, one in the non-binding region). Seeds: 3 in the pilot.
- **Size.** About 7 methods x 4 budgets x 3 seeds = 84 runs plus tuning (N_cfg = 12 x 2 seeds per method family at one budget, about 168 runs). Run time per run is **unmeasured**; the estimate of 10 to 30 CPU-minutes per run (compact CNN, GRU, 1,280 x 30 frames per epoch) is uncalibrated, giving roughly 40 to 130 CPU-hours in the worst case, above anything I would commit to without profiling.
- **Procedure.** (1) Profile one run on the target machine; (2) set a hard budget of at most 24 CPU-hours for the pilot (provisional) and a stop rule: if the projection exceeds it, reduce seeds, then budgets, then methods in that order, never the controls B10 and B11; (3) log every run; (4) stop and report after the pilot.
- **Hardware.** Apple M1, 8 GB, local only; no paid compute. Memory is not the constraint (M1 peak 235 MB); throughput is. GPU/MPS use needs the round-9 hardware verification.
- **Outputs.** Development variances of regret per unit, the decomposition of section 5, coverage-stratified prediction error, and an updated power calculation (section 10). No claim about H1 to H3 from the pilot.

## 10. Statistical power

Before any confirmatory experiment: recompute power from development variance using unit-level (layout, za, zb) clusters, paired differences between methods, and the exact acceptance rule of protocol §9. With 56 units the single-sample minimum detectable effect at worst-case variance is about 0.19; if development variance and pairing do not bring Delta_min = 0.05 within reach, the report states that confirmatory H1 is not achievable with this generator and that results are exploratory (owner decision on gate 7). Enlarging the generator is a separate decision and is not proposed here. The held-out test split stays sealed.

## 11. Not proposed

A novel architecture, loss or mechanism (including the LRC-JEPA-style bypass, which would be a new component needing separate approval); any change to the generator that could favour H1; access to held-out results; neural training of any kind before approval.
