# M2 readiness assessment

Date: 2026-12-10 (revised in round 17b). Status: **assessment and proposal. The only neural work performed is the authorised E0 encoder check and hardware profile (section 8); nothing else here is implemented or authorised.** No new architecture or loss, generator change, held-out access or paid compute is requested by this document. All thresholds marked *provisional* are design defaults to be revised on development evidence and locked before any confirmatory data are touched.

Evidence base: M1 report (`research/experiments/E01/m1/report.md`; the verified results came from source commit `3f397be`, tag `m1-verified-e5056b2`; the hardened cold run is from `751711d`), independent verification of PR #3 head `e5056b2` (verdict: verified with minor corrections), full-text comparisons in `research/literature_review.md`, protocol v0.2.3 §4, §8.

## 1. Verdict

**Not ready to start M2; ready to ask for approval of a bounded, development-only pilot once the items in section 2 are settled.** No scientific blocker was found. The blockers are (a) owner approval of this design, (b) hardening of four weak M1 audit criteria found by the independent review, (c) an encoder-distinguishability check that itself needs a small supervised training and therefore separate approval, and (d) a hardware profile. Statistical claims remain exploratory (owner decision, gate 7).

## 2. Prerequisites and open risks

| # | Item | Type | Status |
|---|---|---|---|
| P1 | Full-text LRC-JEPA and MEMAUDIT review | Protocol §8.6 | **Done** (HTML level; some appendices summarised; see literature register). |
| P2 | Readout interface | Owner decision | **Fixed: state-only primary** (state plus o_T demoted to secondary and reported). |
| P3 | Four weak M1 audit criteria (round 17b hardening): production-path replay with a source-state fingerprint, enforced observation interface, integer capacity validation, measured resource ledger; three brute-force product audits (m up to 3). | Verification debt | **Done at `751711d`/`c56954d`; scientific values identical to the verified results; negative regression tests added. Fresh independent verification of this head is pending.** |
| P4 | Encoder distinguishability (section 8) | Protocol §2 | **Open.** Pixel-level check done in M1 (0 collisions, at least 8 of 64 pixels in the agent cell); learnability is not yet shown. |
| P5 | Hardware verification and profiling | Round 9 | **Open.** One timed profiling run before any budget is committed. |
| P6 | Held-out split sealing | Integrity | **Done:** `research/experiments/E01/m2/split_manifest.json`, committed at `bf2ce87` before any neural code; 64 units = 44 train, 8 validation, 12 test; SHA-256 of sorted test unit ids `544c45dc097dbc336eef575e80321efb189468dd162e9cbc87450679b03d4ab1`. `e01.split.load_units` refuses the test split unless `allow_test=True`. |
| R1 | Statistical power (corrected) | Risk | See section 10. The previous version of this document used a standard deviation of 0.5; that was wrong. Paired differences lie in [-1, 1], so the protocol's worst-case variance is 1, not 0.25. The minimum detectable difference is about 0.33 with 56 units and about 0.75 with about 11 held-out units. |
| R2 | Coverage is thin for counterfactual candidates | Risk | 0.9% of (configuration, candidate) pairs fully covered; the 3-gram proxy removes everything; the filters are non-selective on the evaluation set only because of two documented generator choices. Counterfactual-prediction results must be reported stratified by coverage, never pooled; stratified errors are descriptive and do not establish causality (section 5). |
| R3 | Predictive insufficiency is 0 | Risk | Any learned gap must come from approximation, data, coverage, weighting or optimisation; M2 cannot attribute a gap to missing information. |
| R4 | Theory is not learned capacity | Risk | B_bind (m = 1: 6 to 9 bits) and B_free (10 bits) describe time-indexed machines. A time-invariant recurrent net may need more; B10 and B11 measure this. |

## 3. Balanced prediction weighting (protocol §8.4) - exploratory baseline only

Prediction loss over target components j (a component = one cell of one future observation, for one candidate and one horizon step, or one auxiliary head): L = sum_j w_j l_j / sum_j w_j.

- **Uniform weighting (B4-u0) is mandatory and is the primary reference.** Round 6 shows uniform weighting is a baseline, not a contribution.
- **Inverse-entropy weighting (B4) is an exploratory baseline, not a method under test.** w_j proportional to 1 / max(H_j, h_min), H_j the empirical marginal entropy (bits) of target component j on **training exploration data only**, h_min = 0.05 bits (provisional), weights normalised to mean one.
- **Constant-target dominance audit (required before any B4 run).** A near-constant component (H_j close to 0) receives the largest weight, and h_min only bounds that weight at 20x. Compute, from training data, the share of total weight carried by components with H_j < 0.2 bits and the effective number of components (1 / sum_j w_j^2 for normalised weights). If that share exceeds 50% (provisional) the weighting is dominated by constants and must not be reported as a balanced method. Report the weights per component class (key cell, floor, far-row distractors, walls) as a table.
- **Target representation and loss normalisation (to be fixed before B4).** Targets are per-cell categorical (object type x colour x state, 3 channels of the symbolic cell, as classes) with cross-entropy; each component loss is divided by its entropy-matched chance loss ln(K_j) so that a component at chance contributes 1 regardless of its alphabet size; weighted sum over components is normalised by the sum of weights. Without this normalisation the weighting confounds alphabet size and entropy.
- **Privileged variant (B4-p):** weights from the true relevant-cell mask. Labelled privileged everywhere; cannot support an objective-free claim.
- Sensitivity: h_min in {0.01, 0.05, 0.2}; inverse-variance in place of inverse-entropy. Run only if Stage 3 (section 9) is reached.

## 4. Fair tuning budgets (protocol §8.5)

- Search space per method family: the same number of configurations, N_cfg = 12 (provisional), drawn by seeded random search from a family-specific space of equal size (learning rate, weight decay, hidden width, loss weights, quantiser temperature as applicable). H3 controls and B10/B11 get the same budget.
- Tuning on the development training units only, selection by validation regret on validation units, seeds fixed (tuning uses 2 seeds, final reporting 5 seeds, provisional).
- Equal wall-clock cap per tuning run and equal epochs or gradient steps cap per method family; the full search log (configuration, seed, validation regret, runtime) is saved and reported, including failed and diverged runs.
- Selection metric and tie rule are declared before the first run.
- Readout-probe capacity and data are tuned separately with their own equal budget and reported separately.

## 5. Diagnostics separating representation failure from counterfactual-prediction failure

The M1 instrument allows an exact decomposition because the value of the best decision from any partition of configurations is computable on the finite support. The diagnostics below are **separated by purpose**.

**Exact code oracle (offline diagnostic only).** Group configurations by the learned quantised code at query time and compute the exact Bayes value V_code of the best decision per code (exact, finite support). Representation loss = V(h) - V_code; readout loss = V_code - V_learned-readout; unavailable loss V(s) - V(h) is already separated by M1. *Evaluation distribution:* the oracle is computed on the development (training plus validation) support only, over the full candidate bank, with configurations weighted uniformly within units and units weighted uniformly. A held-out oracle result may be computed only after confirmatory authorisation and must never feed model selection, early stopping, tuning or the choice of which diagnostics to report.

**A. True leakage tests (the readout must not see anything outside the state).**
1. Readout-input audit: the readout's only input is the quantised code (state-only interface), enforced by the function signature and a unit test that perturbs everything else (frame, action, time index) and checks that the output is unchanged.
2. State-substitution leakage test: replace the query-time state of configuration r by the state of a configuration r' with the **same exact decision class and the same code-equivalence class**; the decision must not change. A change means the readout uses information outside the state.
3. Random-label and shuffled-state probes (protocol §8): probe accuracy must fall to chance.

**B. Decision-invariance diagnostics (necessary, not sufficient).** Replace the state by one from a different configuration with the same decision class: the readout decision should be invariant. Failure shows the state or readout carries decision-irrelevant detail the readout is sensitive to; it is not leakage.

**C. Decision-sensitivity diagnostics.** Replace the state by one from a different decision class: the decision should change as the oracle predicts. Failure shows the state does not carry the decision-relevant factor (a representation failure), or that the readout ignores it.

**D. Counterfactual-prediction test.** For states that pass the oracle test (V_code equals V(h) up to a declared tolerance), measure outcome-feature prediction error on candidates, stratified by coverage class (fully covered, partially covered, uncovered; outcome transitions covered or not). **Coverage-stratified errors do not establish causality.** Confounds that vary with coverage: candidate length and number of non-trivial actions; whether the candidate touches a key at all; frequency of the outcome class (label imbalance); position in the evaluation population (layout, unit); whether the transition shares a sub-sequence with training data (the 3-gram proxy); the coverage of the specific key colour; and distance from the exploration action distribution. Required matched comparisons: compare covered and uncovered candidates matched on layout, outcome class, candidate length and key colour; report the matched-pair difference with the number of matched pairs, and report where no match exists. Failure confined to uncovered strata after matching is suggestive of extrapolation failure, not a demonstration.

**E. Sample-efficiency probes and code-usage audit.** Probe sample-efficiency curves for (za, zb) and for the decision class, with random-label controls; number of distinct codes used versus 2^B (section 7).

**F. B11 comparison.** If B11 (privileged supervision at B_bind) also fails D on uncovered strata, the failure is counterfactual extrapolation of the architecture, not of the objective-free objective.

## 6. B10 and B11 specifications (protocol §8)

- **B10 (architecture-matched high-capacity control).** Same encoder and recurrent core, persistent-state budget at B_free (m-specific; m = 1: 10 bits, state-only readout), same objective, tuning budget and data as the compact model; also a full-history variant (B5-type) for the persistent-versus-history contrast. Regret is not assumed zero.
- **B11 (budget-matched privileged-supervision diagnostic).** Same architecture at B_bind (m = 1: 6 to 9 bits), supervised on the exact decision class (63 classes) and, separately, on the factors (za, zb); labelled privileged in every table and figure; it tests whether a learned model of this architecture can use B_bind for good decisions at all, complementing the M1 constructive witness.
- Both use the same readout interface (state-only), the same quantiser and the same unit-level splits.

## 7. Quantised capacity enforcement and leakage prevention

**Capacity.** Three quantities are kept distinct and reported separately: **(1) theoretical code capacity** B = d log2 L bits (an upper bound set by the quantiser grid); **(2) empirical code usage** = log2 of the number of distinct codes actually visited on the development support (and its entropy), which may be far below B; **(3) effective learned capacity** = the information the learned code carries about the decision, measured as the exact V_code gap and the mutual information between code and decision class on the development support. A claim about capacity competition may be made only about (3), not (1). The persistent state is d dimensions, each quantised to L levels (finite scalar quantisation with straight-through gradients); budgets are integers drawn from the M1 table, with several (d, L) at equal B for sensitivity. Specification:

- **Where quantisation applies:** at **every** recurrent step; the quantised vector is the only state carried between steps. The query-time readout receives the quantised code of the final step and nothing else.
- **Permitted query inputs:** state-only primary readout: the code. The secondary readout (code plus the current observation o_T) is labelled and reported separately. No time index, action history, mission, or frame beyond what the recurrent update itself receives at each step. The recurrent update receives the current frame embedding and the previous action, which are the observation and action of the stream, never a privileged field.
- **Numerical precision:** float32 parameters and activations; the quantiser rounds to the L-level grid in float32, with tanh bounding so that rounding is deterministic; bin boundaries are at half-grid points; a unit test checks that codes are identical under float64 re-evaluation of the same weights except within a declared epsilon of a bin boundary, and the fraction of values near a boundary is reported.
- **Recurrent-state enforcement:** the unit test inspects the module graph for any path from a previous hidden value to the next step that bypasses the quantiser (including residual or layer-norm state), and a gradient-flow test verifies gradients reach earlier steps only through the straight-through quantiser. Checks run on every trained model: (i) enumerate distinct codes on the development support and require at most 2^B; (ii) perturbation within a bin leaves all outputs identical (checked in the E0 profile on the quantiser itself); (iii) no hidden buffers or skip connections.
- **Quantiser sensitivity:** repeat key comparisons with alternative (d, L) at the same B and with a different rounding temperature; report whether conclusions depend on the grid.

**Leakage prevention.** (i) Encoder input is the egocentric 56x56 RGB frame only; mission, direction, coordinates, object IDs and `info` are excluded and asserted in tests (M1 gate 4 hardened per P3). (ii) The candidate bank and exploration scripts are independent of z (M1 verified: action-only posterior equals the prior). Action history reveals layout and script identity by design. (iii) Unit-disjoint splits by seeded hash; the test manifest is hashed and frozen before any run; test labels are produced only by a command that requires an explicit confirmatory flag and is not invoked in the pilot. (iv) Training data contain no candidate replays from validation or test units. (v) Readout-training data are drawn from training units only; auxiliary targets are listed per method with their overlap with outcome features. (vi) Tuning never sees test units.

## 8. Encoder distinguishability checks (pre-pilot gate E0)

Needed because M1 showed only pixel distinctness. Using the M2 encoder architecture, small supervised classifiers (this is neural training, so it needs separate approval) must reach, on validation units, at least 0.99 balanced accuracy (provisional) for: carried key colour in the agent cell (4 classes), key colour in the front cell (4), floor tile colour in the front cell (2), distractor symbol per far-row cell (3), with sample-efficiency curves. If the agent cell fails, the instrument is not usable for the observation-measurable family at 56x56 and a documented fallback (symbolic observation, or a larger tile size) must be agreed before any pilot.

## 9. Bounded development-only pilot and hardware budget

- **Scope.** Development units only (training and validation; test sealed), hidden family, m = 1 distractor library, state-only readout. Methods: B4-u0 (uniform), B4 (balanced), observation-predictive GRU, self-predictive baseline with anti-collapse, B10, B11, and the privileged variant B4-p labelled as such. Budgets: B in {6, 8, 10, 12} bits (two inside B_bind, one at the edge, one in the non-binding region). Seeds: 3 in the pilot.
- **Size.** About 7 methods x 4 budgets x 3 seeds = 84 runs plus tuning (N_cfg = 12 x 2 seeds per method family at one budget, about 168 runs). Run time per run is **unmeasured**; the estimate of 10 to 30 CPU-minutes per run (compact CNN, GRU, 1,280 x 30 frames per epoch) is uncalibrated, giving roughly 40 to 130 CPU-hours in the worst case, above anything I would commit to without profiling.
- **Procedure.** (1) Profile one run on the target machine; (2) set a hard budget of at most 24 CPU-hours for the pilot (provisional) and a stop rule: if the projection exceeds it, reduce seeds, then budgets, then methods in that order, never the controls B10 and B11; (3) log every run; (4) stop and report after the pilot.
- **Hardware.** Apple M1, 8 GB, local only; no paid compute. Memory is not the constraint (M1 peak 235 MB); throughput is. GPU/MPS use needs the round-9 hardware verification.
- **Outputs.** Development variances of regret per unit, the decomposition of section 5, coverage-stratified prediction error, and an updated power calculation (section 10). No claim about H1 to H3 from the pilot.

## 10. Statistical power (corrected)

Populations are distinguished: **64** total independent units (layout, za, zb); **56** of them carry candidate-evaluation pairs; the seeded 60/20/20 split gives **44 train, 8 validation, 12 test** units over all 64 (about 11 test units with evaluation pairs). Development units (train plus validation) are used for design and tuning; **only the independent held-out units** can support a confirmatory-style statement.

The protocol's planning figure uses the worst-case variance of a paired difference. Paired normalised-regret differences lie in [-1, 1], so the worst-case standard deviation is 1 (variance 1), not 0.5. For a one-sided 5% test with 80% power, n = (1.645 + 0.84)^2 / delta^2 = 6.18 / delta^2, hence 619 units at delta = 0.10, and the minimum detectable difference is delta = 2.485 / sqrt(n):

| Units | Minimum detectable paired difference (worst-case variance 1) |
|---|---|
| 619 (planning figure) | 0.10 |
| 64 (all units) | 0.31 |
| 56 (units with evaluation pairs) | 0.33 |
| about 11 (independent held-out units) | 0.75 |

The previous version of this document assumed a standard deviation of 0.5 and reported about 0.19 for 56 units; that figure was wrong and is withdrawn. **Pairing does not reduce the worst-case variance**: pairing helps only if the empirical paired standard deviation is below 1, which is a development-data question and is not assumed. Equivalence testing at a small margin needs substantially more units still (3,426 at margin 0.05 in the M1 report) and is out of reach. All statistical statements from this generator are therefore **exploratory**: effect sizes with unit-level bootstrap intervals, no confirmatory claim. Enlarging the generator is a separate decision and is not proposed; the held-out split stays sealed.

## 11. Not proposed

A novel architecture, loss or mechanism (including the LRC-JEPA-style bypass, which would be a new component needing separate approval); any change to the generator that could favour H1; access to held-out results; neural training of any kind before approval.

## 12. Prior-art claim

The literature review is HTML-only (no PDFs were read for some sources; appendices of several papers were summarised). Not finding the exact combination (compact quantised predictive state, decision-relevant delayed evidence, controlled capacity competition from predictable distractors, exact oracle) in that review is **not evidence of novelty**; it records only that the combination was not found in the sources reached. The novelty claim must be re-examined against the primary papers before any external statement.
