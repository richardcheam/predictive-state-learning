# LP02 — variance-normalised latent consistency (Round 42) — LOCKED on owner approval

**Status:** LOCKED at the commit that records Richard's explicit approval of a $0.50 cap (2026-12-11, credit confirmed sufficient by the owner). Exploratory mechanistic follow-up to LP01 (classification unchanged: no meaningful compatibility improvement). The validation data have informed both protocols; LP02 is **not independent confirmation**.

## Question
Does replacing the uncentered target-energy denominator with a target-variance denominator improve functional interchangeability of predicted and encoded latents?

## The only change
LP01: `L = Σ‖ẑ−z‖² / Σ‖z‖²`. LP02: `L = Σ‖ẑ−z‖² / (Σ‖z − μ_h‖² + ε)`, sums over batch and horizons; `μ_h` is the batch mean of the targets at horizon h; target `z`, `μ_h` and the denominator are detached (stop-gradient blocks the target branch only; context encoder and prediction path keep gradients). The **numerator is not centred** (absolute compatibility remains the intended property). Weight 1. **ε = 1e-3** (about 1e-6 of the typical denominator, 700 to 2,000, so it is only a numerical guard).

Same architecture, initialisation, data order (the training rng is not consumed by the loss), optimiser, batch size 64, 6,000 steps. Loss is added to the unchanged pixel and proprio terms.

**Confound, stated before the run:** the change also alters the effective loss weight. Smoke test (local, MPS, seed 0, A, 300 steps): encoded variance fell from a per-sample 3.5–9 to 0.05 to 0.014 within 100 to 300 steps, the denominator fell from about 700 to 2.6, the latent loss became about 50 times larger in gradient norm than the pixel objective (all-parameter gradient norm 56 against 1.0), and the mean energy of the target latents rose to about 1,000. The variance denominator is not a fixed scale: it can shrink with the encoder. A pass or fail therefore cannot be attributed to "centring" alone, and a **degenerate collapse is a plausible outcome**. C2 (information preservation) is the guard against counting such a collapse as success.

## Conditions (all 3 seeds 0, 1, 2; 6,000 steps)
| | task | status |
|---|---|---|
| P (pixel baseline) | A, B | reused, unchanged LP01 checkpoints and evaluations |
| L1 (energy-normalised, LP01) | A, B | reused, unchanged |
| **V** (variance-normalised, weight 1) | A, B | **new, primary** (36,000 steps) |
| **VM** (V with targets rolled by one window over the batch, same denominator because the roll preserves the batch mean and variance) | A only | **new, control** (18,000 steps) |

New predictive training: **54,000 steps**. Post-hoc decoders: V on A and B, 3 seeds, 2,000 steps each = **12,000 decoder steps** (same fitting budget and data as LP01; the P and L1 decoders are reused). No weight-10 variant, no latent-only condition.

## Decision rule (LP01 criteria C1–C4 unchanged, not weakened, per seed on both tasks)
C1: I ≥ 0.7 and ≥ 0.3 above the moment-matched pixel baseline; C2: E→E and P→P readout R² each ≥ 90% of the baseline (primary-target averages); C3: horizon-8 pixel error seed-mean ratio ≤ 0.95 and below 1 on ≥ 2 seeds, or an identifiable substitution-gap reduction ≥ 30% (baseline penalty ≥ 5% with bootstrap lower bound > 0, encoded reference ≤ 1.05 times); C4: horizon-3 error ≤ 1.05 times the baseline and branch correlation not lower by more than 0.05 on every seed. Same four classes and rule as LP01 (`lp02_decide.py` is `lp01_decide.py` with the condition names changed). V is primary. The shuffled control VM is comparable if it reaches ≥ 50% of V's I-improvement or of its horizon-8 improvement; then benefits are not attributed to meaningful future-state supervision. L1 is reported as reference only.

## Additional reports (not criteria)
1. Mean energy `‖μ_h‖²` and variance energy of encoded latents every 100 steps in V and VM (training batches); end-of-training values on validation windows for P, L1, V and VM (`lp02_offset.py`). **LP01 did not record these during training**, so the P and L1 trajectories are unavailable; only their end states exist.
2. Predicted-versus-encoded residual relative to target variance (end of training).
3. Gradient norms of the pixel+proprio objective and of the latent objective every 100 steps (all parameters and encoder only; extra backward passes on the same batch, no rng use).
4. Whether any remaining failure occurs **without offset domination** (pre-registered flag: variance fraction `var/(var+mean energy)` < 0.5 on validation encodings; LP01 counterexample B seed 2, fraction 0.84, I = −0.19).
5. Functional measures alongside cosine similarity: I, readout transfer, horizon-3 and horizon-8 pixel error, branch correlation, substitution and re-anchoring, post-hoc decoder error.

## Monitoring (before locking)
Counters every step: non-finite loss events and low-variance events (denominator below 10, about 1.4% of its initial value of about 700, logged with the running minimum). **Non-finite loss aborts the run and the run counts as a failure, with no repair.** Low-variance events do not abort (the smoke test shows they begin within 100 steps; the numbers are reported and C2 judges the outcome).

## Cost and execution
Established supervised A6000 workflow (`tnr` prototyping, 6 vCPUs, $0.35/h, per-minute billing, instance deleted after downloading outputs and verified empty; no credentials uploaded). Measured LP01 rates: 19.7 steps/s per process with three seed processes in parallel, 15 steps/s for the shuffled control. Estimate: V_A about 5 min, V_B 5.5 min, VM_A 6.5 min per seed, 17 min training in parallel; 3 evaluations and 3 example files per seed about 5 min; upload and setup about 4 min; monitoring adds negligible time. **About 27 to 30 min, about $0.17 to $0.18; with contingency 45 min, $0.26; cap $0.50 (85 min).** Only deletion stops billing; the instance is deleted as soon as outputs are downloaded or at the cap.

## If LP02 fails
The latent-normalisation investigation is closed; no further normalisation variants are proposed. A result in which V passes cannot identify the cause of the LP01 failures, because the change also modifies the effective weighting and the confound above.

## Not done
No tuning, repair runs, weight sweeps, latent-only training, extra credit purchase or automatic payment. No claim of a novel method or of physical composition.
