# M2 readiness assessment

Date: 2026-12-10 (revised in round 17b). Status: **assessment and proposal. The only neural work performed is the authorised E0 encoder check and hardware profile (section 8); nothing else here is implemented or authorised.** No new architecture or loss, generator change, held-out access or paid compute is requested by this document. All thresholds marked *provisional* are design defaults to be revised on development evidence and locked before any confirmatory data are touched.

Evidence base: M1 report (`research/experiments/E01/m1/report.md`; the verified results came from source commit `3f397be`, tag `m1-verified-e5056b2`; the hardened cold run is from `751711d`), independent verification of PR #3 head `e5056b2` (verdict: verified with minor corrections), full-text comparisons in `research/literature_review.md`, protocol v0.2.3 §4, §8.

## 1. Verdict

**Not ready for the full M2 comparison. M1 is closed (PR #3 merged as `d0577f6`). E0 is inconclusive for the key-colour targets because the instrument contains only four distinct key images, so Stage 1 has not been started (section 9).** Learnability of all four target types is shown and the valid-observation interventions pass for floor and distractors (section 8). Statistical claims remain exploratory (section 10). No scientific blocker was found, but R3/R4 bound what any M2 result can mean.

## 2. Prerequisites and open risks

| # | Item | Type | Status |
|---|---|---|---|
| P1 | Full-text LRC-JEPA and MEMAUDIT review | Protocol §8.6 | **Done** (HTML level; some appendices summarised; see literature register). |
| P2 | Readout interface | Owner decision | **Fixed: state-only primary** (state plus o_T demoted to secondary and reported). |
| P3 | M1 audit hardening (production-path replay incl. `chg`, enforced observation interface incl. tile factors, integer capacity validation, measured ledger with the test process's own exit status, three brute-force product audits, negative regression tests) | Verification debt | **Done and merged:** PR #3 merged into `main` as `d0577f6` after three independent verifications (all "verified with minor corrections"); final cold run from `f8af68c`, 61 tests passed at the same commit, scientific values identical to `e5056b2`. Residual audit limits are listed in the M1 report. |
| P4 | Encoder distinguishability (section 8) | Protocol §2 | **Not closed.** Learnability shown, but the instrument contains only four distinct key-colour images (one per colour for the carried key and for the front-cell key, identical in training and validation units), so key-colour dependence on the target cell cannot be tested beyond 12 valid image pairs; see section 8 and the round-18 results. |
| P5 | Hardware verification and profiling | Round 9 | **Done** (section 8): CPU 58 to 67 sequences/s, local Metal GPU 405 sequences/s for the encoder plus quantised recurrent core; CPU/MPS numerical and quantisation agreement checks are still required before MPS is used for Stage 1. |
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
- **Target representation and loss normalisation (to be fixed before B4).** Targets are per-cell categorical (object type x colour x state, 3 channels of the symbolic cell, as classes) with cross-entropy; each component loss is divided by ln(K_j), the cross-entropy of a **uniform predictor over the K_j classes** (uniform-class chance cross-entropy; it is not matched to the component's entropy), so that a component predicted uniformly contributes 1 regardless of its alphabet size; the weighted sum over components is normalised by the sum of weights. Constant targets (K_j = 1, or empirical entropy 0 on the training data) are handled explicitly: they are removed from the weighted loss (ln K_j = 0 would divide by zero), receive weight 0, and are instead monitored by an exact-prediction check (the model must predict the constant, and any deviation is reported separately). Without normalisation the weighting confounds alphabet size and entropy.
- **Privileged variant (B4-p):** weights from the true relevant-cell mask. Labelled privileged everywhere; cannot support an objective-free claim.
- Sensitivity: h_min in {0.01, 0.05, 0.2}; inverse-variance in place of inverse-entropy. Run only if Stage 3 (section 9) is reached.

## 4. Fair tuning budgets (protocol §8.5)

- Search space per method family: the same number of configurations, N_cfg = 12 (provisional), drawn by seeded random search from a family-specific space of equal size (learning rate, weight decay, hidden width, loss weights, quantiser temperature as applicable). H3 controls and B10/B11 get the same budget.
- Tuning on the development training units only, selection by validation regret on validation units, seeds fixed (tuning uses 2 seeds, final reporting 5 seeds, provisional).
- Equal wall-clock cap per tuning run and equal epochs or gradient steps cap per method family; the full search log (configuration, seed, validation regret, runtime) is saved and reported, including failed and diverged runs.
- Selection metric and tie rule are declared before the first run.
- Readout-probe capacity and data are tuned separately with their own equal budget and reported separately.

- **Budget policy.** If the budget must shrink, reduce in this order: redundant methods and capacity conditions first (for example the second quantiser grid, extra h_min values, the privileged variant B4-p), then tuning width, and only then seeds or units of the primary comparisons. Replication of the primary comparisons (uniform-weighting predictive model, B10, B11 over the same budgets and splits) is protected; B10 and B11 are never dropped.

## 5. Diagnostics separating representation failure from counterfactual-prediction failure

The M1 instrument allows an exact decomposition because the value of the best decision from any partition of configurations is computable on the finite support. The diagnostics below are **separated by purpose**.

**Exact code oracle (offline diagnostic only).** Group configurations by the learned quantised code at query time and compute the exact Bayes value V_code of the best decision per code (exact, finite support). Representation loss = V(h) - V_code; readout loss = V_code - V_learned-readout; unavailable loss V(s) - V(h) is already separated by M1. *Evaluation distribution:* two estimates are always reported separately and never pooled: (i) the **train-support estimate** (code groups and best decisions fitted and scored on the training units, which measures fit) and (ii) the **validation-only diagnostic estimate** (code groups from the training support applied to validation configurations, scored against the exact validation oracle, which measures generalisation), over the full candidate bank, with configurations weighted uniformly within units and units uniformly. Per-unit and leave-one-layout-out values are reported beside any pooled development number, and a pooled development diagnostic is never used to hide a train-validation gap. A held-out oracle result may be computed only after confirmatory authorisation and must never feed model selection, early stopping, tuning or the choice of which diagnostics to report.

**A. True leakage tests (the readout must not see anything outside the state).**
1. Readout-input audit: the readout's only input is the quantised code (state-only interface), enforced by the function signature and a unit test that perturbs everything else (frame, action, time index) and checks that the output is unchanged.
2. State-substitution leakage test: replace the query-time state of configuration r by the state of a configuration r' with the **same exact decision class and the same code-equivalence class**; the decision must not change. A change means the readout uses information outside the state.
3. Random-label and shuffled-state probes (protocol §8): probe accuracy must fall to chance.

**B. Decision-invariance diagnostics (necessary, not sufficient).** Optimal actions can be tied, so "same decision class" is not "same action". Replace the state by one from a different configuration with the same objective-conditioned optimal-action set: the readout's chosen action must lie in the optimal-action set of the original objective (a different but equally optimal action is not a failure). Failure shows the state or readout carries decision-irrelevant detail the readout is sensitive to; it is not leakage.

**C. Decision-sensitivity diagnostics.** Run only on objectives for which the **optimal-action sets of the two states are disjoint** (otherwise a single action may be optimal for both and no change is predicted): replace the state by one from such a configuration; the readout's action should leave the first optimal set and enter the second. Report the number of eligible pairs per objective; pairs with overlapping optimal sets are excluded, not counted as passes. Failure shows the state does not carry the decision-relevant factor (a representation failure), or that the readout ignores it.

**D. Counterfactual-prediction test.** For states that pass the oracle test (V_code equals V(h) up to a declared tolerance), measure outcome-feature prediction error on candidates, stratified by coverage class (fully covered, partially covered, uncovered; outcome transitions covered or not). **Coverage-stratified errors do not establish causality.** Confounds that vary with coverage: candidate length and number of non-trivial actions; whether the candidate touches a key at all; frequency of the outcome class (label imbalance); position in the evaluation population (layout, unit); whether the transition shares a sub-sequence with training data (the 3-gram proxy); the coverage of the specific key colour; and distance from the exploration action distribution. Required matched comparisons: compare covered and uncovered candidates matched on layout, outcome class, candidate length and key colour; report the matched-pair difference with the number of matched pairs, and report where no match exists. Failure confined to uncovered strata after matching is suggestive of extrapolation failure, not a demonstration.

**E. Sample-efficiency probes and code-usage audit.** Probe sample-efficiency curves for (za, zb) and for the decision class, with random-label controls; number of distinct codes used versus 2^B (section 7).

**F. B11 comparison.** B11 (privileged supervision at B_bind) is reported beside D as a reference. If B11 also fails D on uncovered strata, that is consistent with several explanations (architecture or recipe, optimisation, data coverage, capacity enforcement, or the confounds listed in D); it does not by itself identify architectural extrapolation failure, and no causal attribution is made without matched or interventional comparisons.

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

## 8. Encoder distinguishability check E0 (executed, development units only)

**What was run (first E0 run; the Round 18 repair is below).** Split manifest sealed first (`bf2ce87`; test units SHA-256 `544c45dc...3d4ab1`; test split never loaded: `test_units_loaded` is 0 in the results and `load_units` refuses it). Encoder: small CNN (464,886 parameters, 4 conv layers, 128-d embedding, one linear head per target) on 56x56 RGB frames that equal MiniGrid's agent-POV render (checked on 200 frames). Frames come from exploration and random candidate replays of the 44 training units (1,135 unique base frames) and the 8 validation units (373 base frames, 13.8% of the validation draws not present in training); distractor symbols are overlaid at random on the 3 far-row cells. Training sample sizes 128 to 4,096 frames, 3 seeds each, fixed recipe (AdamW, cosine schedule, 1,000 + N steps up to 4,000). Metric: validation balanced accuracy over the colour classes when the object is present; presence/absence is reported separately in `e0_results.json`. Results: `research/experiments/E01/m2/e0_results.json`, figure `e0_sample_efficiency.png`, ledger `ledger.jsonl`. A first attempt (`first_attempt/`) is kept; it used a cell-swap dependence test and an MPS bug in the profile.

**Validation balanced accuracy (mean of 3 seeds).**

| Target | 128 | 512 | 1,024 | 2,048 | 4,096 |
|---|---|---|---|---|---|
| Carried key colour (agent cell) | 0.09 | 0.07 | 0.11 | 1.00 | 1.00 |
| Key colour in front cell | 0.12 | 0.09 | 0.10 | 1.00 | 1.00 |
| Floor tile colour in front cell | 0.85 | 0.97 | 0.99 | 0.97 | 0.995 |
| Distractor symbol (3 far-row cells) | 0.92 | 1.00 | 1.00 | 1.00 | 1.00 |

Threshold 0.99 (provisional) reached at: keys 2,048 frames (the 128 to 1,024 values are below chance for 4 classes, so under this recipe the key targets were not learned at all below 2,048; I did not test whether more steps would change that, so the sample-efficiency threshold is recipe-dependent); floor at 1,024 and 4,096 but not at 2,048 (0.97, one seed 0.966), so the floor result is not monotone; distractors at 512.

**Dependence on the target cell.**
- *Masked-cell control* (a model trained and tested with the target cell blanked): chance for all targets (keys 0.25 against chance 0.25 and 0.26; floor 0.44 against 0.50; distractors 0.33). The target colour is not recoverable from the rest of the frame in distribution.
- *Minimal colour edit* (change only the colour of the object in the target cell; 1,500 edits per target and seed): predictions follow the edited colour for keys (1.00, all seeds), floor (0.984, 0.989, 0.999), and never stay at the old colour.
- *Cell-swap composites* (copy the target cell from another frame into this frame's context): the object targets do **not** follow (carried key 0.31, front key 0.71, floor 0.60 overall); distractors do (1.00). These composites are out of the training distribution, so this is not by itself evidence of a shortcut, but it means the model's behaviour on composites is not explained by the target cell alone, and I do not claim that it is.
- *Off-target invariance* (edit a non-target cell, prediction must stay): **not obtained**. The selection condition found zero eligible frames in every run, so no number exists. This is a defect of the test, not a result.

**Verdict on E0 under the declared criteria:** learnability, distractor dependence and the minimal-edit and masked-control checks pass; the off-target invariance check is missing and the swap test fails for the object targets, so `depends_on_target_cell` is False for those three targets in the machine-readable verdict. I do not substitute symbolic observations or raise the resolution. **Proposed controlled fallback if the owner wants the criterion met:** fix and rerun the off-target test with saved checkpoints (about 35 minutes of CPU), add a second in-distribution intervention (re-render a different real frame that differs only in the target cell, available in the unit data), and keep the observation interface unchanged. Larger sample sizes (at least 2,048 frames) are required for the key targets in any M2 encoder pretraining.

### Round 18 repair (`e01/e0_repair.py`, results `e0_repair_results.json`, ledger `ledger.jsonl`)

*Why a re-execution.* The first E0 run saved no checkpoints, confusion matrices or training curves and did not seed the encoder initialisation, so its models could not be recovered. The repair repeats the **same recipe and sizes** (no new sweep, no change of the observation interface) with seeded initialisation, saves checkpoints (outside git; SHA-256 in the results), confusion matrices, class counts, duplicate statistics and training curves, and evaluates interventions built only from **real validation frames**. Pass criteria were committed in the module docstring before the run (`6fd49b1`). The original first-run numbers remain in `first_attempt/`.

**What the data contain (new negative finding, instrument property).** The generator produces exactly **four distinct carried-key images and four distinct front-cell-key images, one per colour**, identical in training and validation units (a symbolic enumeration over the whole candidate bank gives the same counts: train 1/1/1/1 and val 1/1/1/1 against 466 and 158 non-key images). Key colour is therefore visible in a single view per colour; the validation draws for keys are the training images with different distractor overlays. This limits what any encoder check on keys can show: no unseen key frames exist, only 12 valid ordered pairs of key frames differing in the key cell alone, and zero valid pairs differing in a single other cell while a key is present. The key results are not evidence of generalisation to new visual contexts.

**Validation balanced accuracy** (colour classes among frames where the object is present; same ordering as before, 3 seeds): 128/512/1,024 frames: keys 0.23 to 0.34 (chance 0.25), floor 0.94 to 1.00, distractors 0.91 to 1.00; 2,048 and 4,096 frames: **1.00 for all four groups in all seeds**.

**Below-chance small-sample key accuracy explained, not removed.** The earlier below-chance values (0.07 to 0.12) were an artefact of the metric: the model predicts the *none* class on 45 to 79% of key-present frames at 128 to 1,024 frames (confusion matrices, `fraction_predicting_none`), which scores zero colour accuracy; with argmax restricted to colour classes the accuracy is 0.23 to 0.34, i.e. chance. The training curves show that at 512 frames the training batches are fit (training accuracy 0.998 by step 400) while validation draws, which differ only in distractor overlay, are not: the encoder at small sizes fits the training images including their overlay and does not read the key cell in a way that survives a new overlay. At 2,048 frames and above all seeds read it correctly (none predicted 0%). Sample size and number of training steps (1,000 + N, capped at 4,000) co-vary in this recipe, so the data effect and the step effect are **not separated**; I did not run a sweep to separate them. The key-versus-distractor sample-efficiency difference is an exploratory observation, not evidence for H1.

**Interventions on valid observations** (N = 4,096; 3 seeds):
- Target-cell pairs (two real frames identical except the target cell; shared random overlay): carried key 12 of 12 pairs followed in all seeds (3 per class, every valid pair; below the declared 20 per class, so the rule is not evaluable); front key 12 of 12 likewise; floor 40 pairs, followed in 0.975, 0.975 and 1.00 (per class 0.95 to 1.00).
- Off-target, same base frame with a different distractor overlay (1,500 frames): keys 1.00; floor 0.967, 0.977, 0.997 (class means 0.96 to 0.97 for seed 0), so the overlay does perturb the floor reading in up to 3% of frames.
- Off-target, real frames differing in one non-target cell: floor 14 of 14 kept (1.00); keys **none exist** in the instrument, so this check cannot be run for keys.
- Distractor targets keep their labels when the base frame changes (1,500 frames): 1.00 in every run.
- Cell-swap composites (original out-of-distribution test, repeated): carried key 0.98, front key 0.99, floor 0.82 (seeds 0.80 to 0.86), distractors 1.00. These differ from the first run (0.31, 0.71, 0.60) because the composite sampling differs (the first run forced half the pairs to change label) and the models differ; the composite result is not stable across implementations, so it is kept as a statement of out-of-distribution fragility and not interpreted further. Valid-observation dependence is the pairs above.
- Previously unseen validation frames (13.8% of validation draws): only floor and distractor targets have any (205 floor-colour frames, all correct at 1.00); the unseen set contains **no key frames**.

**Verdict on the declared criteria (S1 to S3).** Floor and distractor targets pass S1 to S3 (floor on the 20 per class pairs at the 0.95 boundary for some seeds). Key targets pass S3 and the overlay intervention and every valid pair that exists, but S1 is not evaluable under the 20-per-class rule and the single-cell off-target check has no valid observations. By the rule I declared in advance, E0 is therefore **inconclusive for the key targets** and I did not start Stage 1. The facts that bear on that decision are: the 12 valid key pairs are all followed, the masked-cell control is at chance, the encoder reads the carried and front key colour when it has at least 2,048 frames, and the only evidence of invariance to unrelated visual change for keys is the distractor overlay.

**Hardware profile** (`profile_results.json`; Apple M1, 8 GB, 4 torch threads, float32; encoder plus GRU-cell core with finite scalar quantisation at every step; batch 32, T = 30; 6 timed iterations, so rough):

| Budget (d x L) | Parameters | Train step (s) | Sequences/s | Frames/s |
|---|---|---|---|---|
| 6 bits (6 x 2) | 465,063 | 0.50 | 63.9 | 1,916 |
| 8 bits (4 x 4) | 464,055 | 0.48 | 67.2 | 2,016 |
| 10 bits (5 x 4) | 464,556 | 0.49 | 65.8 | 1,975 |
| 12 bits (6 x 4) | 465,063 | 0.56 | 57.7 | 1,730 |

Encoder alone: 303 training frames/s, 3,052 inference frames/s. Local Metal GPU (not a paid resource), 10-bit model: 405 sequences/s, about 6 times the CPU rate. Peak resident memory 557 MB for the profile and 651 MB for E0, against 8 GB. The profile reports distinct codes of an **untrained** network on random inputs (1 to 6 of 64 to 4,096): theoretical capacity is not empirical use, as expected before training; bin-perturbation invariance holds for the quantiser at every budget.

**Resources actually spent in E0 work** (ledger, user plus system CPU, all runs including the failed first profile): wall 5,432 s (90.5 minutes), CPU 11,790 s (3.27 CPU-hours): first attempt 3,899 CPU s, second E0 and profile 4,446 CPU s, Round 18 repair 3,444 CPU s. The repair is logged at commit `52864b8` (documentation commits after the code commit `6fd49b1`; the code did not change). No paid compute; host CPU only, GPU not used for training. Stopped as instructed.

## 9. Staged feasibility plan (replaces the 252-run pilot)

Measured throughput changes the earlier uncalibrated estimate: one 10-bit training step of a batch of 32 sequences takes 0.49 s on CPU and 0.08 s on the Metal GPU. Per-epoch time is not yet measured on real data (the frame count per epoch depends on the number of configurations per unit; the profile's 880-configuration figure is an assumption).

- **Stage 0 (done; key targets inconclusive, section 8).** Encoder learnability and valid-observation interventions.
- **Stage 1: neural feasibility, one seed, minimal budget (NOT STARTED; round 18 authorised it only after E0 demonstrates reliable target sensitivity and off-target invariance, which it did not for keys).** B11 (privileged supervision at B_bind) and B10 (B_free) only, at one budget each, on development training units, one seed, state-only readout, hard cap 3 CPU-hours (or 1 GPU-hour). Go if B11 reaches validation decision-class accuracy clearly above the action-only baseline and the quantiser checks of section 7 pass; no-go if neither trains stably, in which case stop and report.
- **Stage 2: single-method comparison.** Uniform-weighting predictive model against B10 and B11, 2 to 3 budgets (for example 6, 10, 12 bits), 3 seeds, validation units only, the diagnostics of section 5. Cap 12 CPU-hours (provisional); decision after Stage 1 timings.
- **Stage 3 (conditional on Stage 2 and a separate approval):** balanced-weighting baseline (after the dominance audit of section 3), the full predictive-method comparison, the sensitivity sweeps and the equal tuning budget of section 4.
- **Per-stage rules:** log every run in the ledger; stop if the projection exceeds the stage cap; the budget policy of section 4 applies; no held-out access; every stage ends with a report and a stop.
- **Hardware.** Apple M1, 8 GB, local only, no paid compute. Memory is not binding (peak 651 MB); throughput is.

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
