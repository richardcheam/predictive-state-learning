# LP01 — does a latent prediction objective make predicted latents functionally interchangeable with observed ones? (PROPOSAL, not approved, nothing trained)

Round 40. Owner approval is required before any training or paid compute. Existing data, architecture and checkpoints are reused; no new dataset is proposed.

## 1. Motivation and a fact established before proposing anything

OC01 found that predicted latents have 4 to 8 times the norm of encoded latents and cosine of about 0.2 with them, while decoding well. I did not assume this is harmful. A baseline-only, evaluation-only check on the existing pixel-baseline checkpoints (`oc01_r40_feasibility.py`, results in this directory, 3 seeds, validation windows, ridge readouts with fixed λ = 1 on image-derived observable features of the true future frame such as arm and drawer position per camera) shows:

- A readout fitted on **encoded** latents fails on **predicted** latents: R² far below zero (for example arm x, horizon 3: −11.7), and stays at about zero or below after **unsupervised moment matching** of the predicted latents to the encoded ones (arm x +0.28, arm y −0.67, drawer x +0.05, front arm x −0.05).
- A readout fitted on **predicted** latents recovers nearly the encoded ceiling (arm x 0.91 against 0.94; arm y 0.71 against 0.75; drawer x 0.87 against 0.88; front arm x 0.82 against 0.88). The tested features are recoverable from predicted latents in a different coordinate system (recoverability of these image-derived features only; not preservation of all physical information).
- The same holds in B (arm features: ceilings 0.84 to 0.97, predicted-trained controls 0.84 to 0.96, transferred readouts mostly at or below zero after moment matching). In B the "drawer" features are a green scene element, not a drawer, and are excluded.
- Decoded predictions stay good (pixel MSE at horizon 3 is 0.0033 against copy-last 0.0043 in A), so the gap is invisible to the pixel metrics that OC01 used.

So there is a large, measurable baseline gap with a trivial-fix control (moment matching) and an information-preserving control (predicted-trained readout): the test below can fail.

## 2. Prior-art check (short, targeted; search snippets only, papers not read in full)

Latent-prediction objectives are **established**, not new: TD-MPC's latent consistency loss with a stop-gradient or EMA target encoder ([arXiv 2203.04955](https://arxiv.org/pdf/2203.04955.pdf)); simplified temporal-consistency RL with momentum-encoder targets and a cosine loss ([arXiv 2306.09466](https://arxiv.org/pdf/2306.09466)); JEPA-style world models trained without reconstruction (PLDM, [arXiv 2502.14819](https://arxiv.org/pdf/2502.14819); DINO-WM, [arXiv 2411.04983](https://arxiv.org/pdf/2411.04983); LeWorldModel [arXiv 2603.19312](https://arxiv.org/pdf/2603.19312)); and 2026 reports that latent prediction helps longer-horizon prediction ([arXiv 2610.34663](https://arxiv.org/pdf/2610.34663), [arXiv 2608.25017](https://arxiv.org/pdf/2608.25017), [arXiv 2607.21645](https://arxiv.org/pdf/2607.21645)). I did not find, in the snippets, a measurement of **functional interchangeability** (readouts trained on encoded latents applied to predicted latents, against predicted-trained and moment-matched controls) for a model that **keeps** its pixel objective. That is the unresolved question LP01 asks; the check is short and not exhaustive, so I do not claim novelty. Consequently this is a modest, controlled test of an established objective, not an invention.

## 3. Hypothesis and the test that can disprove it

**H1.** Adding a latent prediction loss to the pixel-predictive model (same architecture, parameters and training budget) makes predicted latents functionally interchangeable with encoded latents and improves downstream predictive behaviour.

Latent similarity alone is not evidence. H1 is **supported only if both** of the following hold, in **both** tasks, for **all 3 seeds** in direction (per-seed values reported):

- **Interchangeability (I).** Mean over primary targets (ceiling R² ≥ 0.7 in the baseline: A: top arm x, top arm y, top drawer x, front arm x, front drawer x; B: top arm x, top arm y, front arm x, front arm y) of the clipped index I = max(−1, R²(readout trained on encoded, applied to predicted) / R²(readout trained on predicted, applied to predicted)) at horizon 3, **I(L) ≥ 0.7 and I(L) − I(P, moment-matched) ≥ 0.3**. The baseline index at horizon 3, mean over the primary targets and seeds, is −1.0 without correction (clipped; raw R² about −10 to −250) and −0.08 (A) and −0.27 (B) after moment matching. Clearing the moment-matched baseline matters because matching norms is a trivial fix.
- **Function (D).** At least two of three: (D1) decoded pixel MSE at horizon 8 (training horizon is 3) at least 5% lower than P in the seed mean and lower in at least 2 of 3 seeds; (D2) substitution gap (section 5) reduced by at least 30%; (D3) branch-correlation of predicted hand displacement (G0.3 metric, existing matched-start branches) not lower than P by more than 0.05 on any seed. **And** the horizon-3 decoded pixel error not more than 5% worse than P on any seed.

**Disproved (functional form) if** I improves but fewer than two D criteria hold (similarity without function); or I does not exceed the moment-matched baseline by 0.3 (no real improvement); or horizon-3 error is more than 5% worse. These thresholds were chosen before any L run, from the baseline spread; the owner may change them before approval but not afterwards.

## 4. Conditions (one change at a time)

All use the existing 3 seeds, data order, hyperparameters, 6,000 steps, parameter count (no new parameters) and the A and B datasets; the pixel baselines are the **existing Aonly and Bonly checkpoints** (paired by seed and data order; no retraining).

- **P** (existing): pixel objective.
- **L1**: P plus the latent loss, λ = 1: L_lat = mean over h of ‖ẑ_{t+h} − sg(z_{t+h})‖² / (mean ‖z_{t+h}‖² + ε), where z are encodings of the true future frames with stop-gradient (so the encoder gets gradients only from the pixel objective, and collapse is prevented by the reconstruction loss). The relative form is scale-free. Extra compute is three no-grad encoder passes per sample; budget is matched in steps and parameters, not in FLOPs (reported).
- **L10**: λ = 10, declared in advance so that a null result for L1 cannot be blamed on a weak weight; not tuned afterwards.
- **M (control, A only)**: L1 with the targets taken from another window of the batch (shuffled), to test whether informative targets, not any added regulariser, matter.
- **Not in the first experiment: latent-only** (section 7).

Runs: L1 and L10 on A and B, M on A: 5 conditions × 3 seeds × 6,000 = 90,000 steps.

## 5. Evaluation (horizon 3 as trained, plus rollouts to 8)

1. **Readout transfer** (the I index above) on image-derived observable features from the true future frame. Report ceilings, E→P transfer, moment-matched E→P, P→P control, per target, per seed, with episode-bootstrap intervals conditional on seeds.
2. **Privileged probes** (hand position, drawer opening), reported separately with their measurement floors (ceiling readouts from encoded latents) and the P→P control; no representation update from privileged state. Block position is excluded: it is not reliably measurable at 64 px. No object-level physical claim will be made.
3. **Longer-horizon stability:** decoded pixel error against copy-last at horizons 1 to 8; latent norm ratio and cosine against encoded latents at each horizon.
4. **Integrating new observations:** substitution gap = decoded error at the next frame when the newest context latent is predicted rather than encoded (S); re-anchoring ratio = error at horizons 5 to 8 when the encoded latent of frame t+4 is injected into an ongoing rollout, against the open-loop rollout.
5. **Action-conditioned accuracy:** branch-correlation metric on the existing matched-start branches and the A and B action-versus-blind comparison already measured for P (blind L models are not trained; D3 is the criterion).
6. **Post-hoc decoder interface** (fair interface for any representation): freeze the trunk, fit a fresh decoder on **encoded** latents only (2,000 steps), apply it to predicted latents; applied to P, L1 and L10 identically.

Evaluation windows: A_val and B_val (never trained on); C is not used. Everything computed on real observations; no segmentation.

## 6. Cost from measured A6000 throughput

Measured (Round 35 to 37): 30.6 steps/s including warm-up, 35 steps/s steady for one process; with three parallel processes about 20 it/s each (aggregate about 60 steps/s; Round 37 trained 90,000 steps and 21 evaluations in about 40 minutes). L adds three no-grad encoder passes: assume +25% time (**assumption, not measured**).

| Item | Estimate |
|---|---|
| Training 90,000 steps at 60 steps/s with +25% | about 31 minutes |
| Evaluation (15 new checkpoints plus 6 baseline; the local MPS run took about 2.5 minutes per task for 3 checkpoints; on the A6000 assume about 10 minutes in total) | about 10 minutes |
| Create, upload (0.5 GB), download, delete, verification | about 10 minutes |
| **Total about 51 minutes, $0.30; with a 1.5× contingency 77 minutes, about $0.45** | request a cap of **$0.75** (cap is an operating limit, not a provider limit) |

Same supervised protocol as before: no credit purchase or automatic payment, no credentials uploaded, instance deleted and verified before any further work, a running instance costs about $0.35 per hour. Local alternative: M1 MPS rate about 5 to 7 steps/s makes L1 on A alone about 1 hour; the full set would take about 4 hours and is not recommended.

## 7. Latent-only condition (separate stage, only after stage 1 and separate approval)

Encoder f, predictor g and **EMA target encoder** (momentum 0.99, no gradient to the target), no decoder in training. Collapse prevention: a variance hinge keeping each latent dimension's batch standard deviation at or above 1 and a covariance decorrelation term, with weights fixed a priori and not tuned. **Fair interface:** the post-hoc decoder and readouts of section 5.6, fitted on encoded latents only, applied identically to P and L. **Collapse diagnostics** (stated before running): per-dimension standard deviation, effective rank of encoded latents, and ceiling readout R² from encoded latents; the run is declared **collapsed/failed** if the ceiling readouts fall below 90% of P's or the effective rank falls below half of P's. The comparison would then be latent-only against P under the same post-hoc interface, with the same matched budget (3 seeds, 6,000 steps, 2 tasks: 36,000 steps, about $0.25). The hypothesis and falsification rules for that stage are to be written after stage 1.

## 8. Why the existing data and architecture suffice, and what they cannot answer

Sufficient: A and B contain enough varied arm and drawer or block motion, readout targets with high ceilings exist (0.75 to 0.97), the baseline gap is large, and every comparison is paired by seed. **Cannot** answer: any object-level or physical-composition claim (measurement unreliable at 64 px, Round 38 and 39), whether the finding transfers to other architectures or datasets, or continual-learning behaviour. A new dataset is not justified before stage 1.

## 9. Not proposed

E01, WM01 and drawer composition experiments are not resumed; no compatibility mechanism; no architecture change besides the added loss term.
