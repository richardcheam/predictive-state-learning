# OC01 Stage 1 protocol — ordinary predictive baselines (G0 and G1), LOCKED

Locked at the commit that introduces this file, before any scientific training. The smoke test of `oc01_baselines.py` (30 steps per condition on a data subset) is engineering only and is discarded. G2 to G4 and the C-based criteria stay provisional and are not tested in Stage 1.

## 0. Honest status of the data

- **C test data were inspected** during the Round 33 structural audit (regime fractions, success rates). The experiment is therefore **not blind and not confirmatory** with respect to C. C results in Stage 1 are descriptive. G0 and G1 do not use C at all.
- A and B validation sets (`A_val_*`, `B_val_*`) are used for G0 and G1. They were generated before any training and were not inspected beyond success rates and sizes. No hyperparameter or checkpoint selection uses them: every run trains for the fixed step count and the final checkpoint is evaluated.
- Training, validation, test and few-shot data use disjoint seed ranges (A 10000, B 20000, C test 30000 and 30200, C few-shot 31000, C few-shot validation 32000, branches 40000 to 42000). Branch data were regenerated for Round 34 to include two context frames before each branch point.

## 1. Conditions and shared computation (3 seeds: 0, 1, 2)

One architecture for every condition (about 3.0 M parameters; conv encoder, MLP dynamics over 3 context frames with actions and scaled proprio, conv decoder, proprio head). Step budget S = 6,000 per phase, batch 64 windows, AdamW lr 1e-3 constant, optimiser state reset at each phase, TF32 allowed. No early stopping, no tuning.

| Run | Phase | Data | Starts from | Notes |
|---|---|---|---|---|
| Aonly | S | A | scratch | also the "after A" checkpoint for sequential conditions |
| Bonly | S | B | scratch | |
| Aonly_blind, Bonly_blind | S | A / B | scratch | action input zeroed in training and evaluation; otherwise identical |
| FT | S | B | Aonly | sequential fine-tuning, all parameters |
| FZ | S | B | Aonly | encoder frozen, dynamics, decoder and proprio head trained |
| RP | S | B (48 per batch) plus A replay (16 per batch) | Aonly | replay buffer is a fixed random 5% of A windows |
| Joint | 2S | A and B, 32 plus 32 per batch | scratch | matched total exposure to the sequential runs |

Shared checkpoints: Aonly is trained once per seed and reused by FT, FZ, RP. Total training: 9 S per seed (Aonly, Bonly, 2 blind, FT, FZ, RP, Joint 2S), 162,000 steps for 3 seeds (54,000 per seed; corrected in Round 37 from an arithmetic error that omitted the seeds; no scientific content changed). Joint and FZ and RP are not required by G0 or G1; they are included because the owner listed them as initial conditions and cost little relative to the total (they are 4 of 9 S per seed).

Capacity: every condition uses the same module and the same parameter count. Routing is not used in Stage 1 (single module per model). Replay sees only the 5% A buffer; no condition has access to C.

## 2. Evaluation definitions

- **Windows.** 3 context frames and 3 predicted frames (6 frames, 5 actions). The first context action transition and all later ones follow the data. Open-loop rollout: after the context only predicted latents and predicted proprio are fed back; no future observation or proprio enters the predictor.
- **Horizon 3** denotes the third predicted frame (the third step after the last context frame). Horizons 1 and 2 are reported secondarily.
- **Motion mask.** Pixel (both cameras, 6 channels) is moving if the maximum over channels of the absolute difference between the ground-truth frame at the evaluated horizon and the last context frame exceeds 0.05 (intensities in [0, 1]). The mask is computed from ground truth pixels only.
- **Metric.** Per window: sum over moving pixels of the channel-mean squared error between predicted and true pixels. **Aggregation:** sums are added per episode; the split-level error is the ratio of total masked error to total moving pixels (pooled over all windows of the split; windows without moving pixels contribute zero to both). **Normalisation:** relative improvement over a reference r is `1 - E_model / E_r` using the same mask and windows (the pixel count cancels). Copy-last-frame reference predicts the last context frame at every horizon.
- **Stationary-frame control.** Windows with fewer than 0.1% moving pixels at horizon 3: unmasked MSE of the model and of copy-last are reported; the model must not hallucinate motion (reported, not gated).
- **Uncertainty.** 95% bootstrap intervals, 1,000 resamples of episodes within each seed (windows stay with their episode), seed estimates then averaged; per-seed values always reported.
- **Regime labels (evaluation only; privileged simulator state).** Contact window: the hand is within 0.06 m of the block (B, C) or of the drawer handle (A, C) at the last context frame, or the block or drawer moves by more than 1 mm between the last context frame and the third predicted frame. Free window: the complement. For C: drawer-moving, block-moving and placement windows (block within 0.12 m horizontally of the drawer and moving or grasped) are reported separately.
- **Separate targets.** Pixel motion-masked error (all moving pixels); proprio prediction error (mean squared error of the scaled proprio head, horizon 3); object position error through **evaluation-only probes**: an MLP readout from detached latents to drawer position (trained on A training windows) and block position (trained on B training windows), 1,500 Adam steps, batch 256, identical for every condition, gradients never reach the encoder or predictor. Probe error on real latents (floor) and on copy-last latents is reported next to the predicted-latent error. Drawer, block and proprio errors are reported separately and are never pooled into one score.

## 3. Locked criteria

**G0 (working baselines), evaluated on A_val and B_val separately, seed-mean with 95% interval and per-seed values:**
1. Pixel: relative improvement of Aonly over copy-last on A_val and of Bonly over copy-last on B_val, horizon 3, all windows, is at least 20%, with the seed-mean interval lower bound above 10%.
2. Action use: relative improvement of Aonly over Aonly_blind on A_val contact windows and of Bonly over Bonly_blind on B_val contact windows, horizon 3, is at least 10%, with the seed-mean interval lower bound above 0.
3. Matched-start branches (A, B and C branch data, contact branch points only): within-group Pearson correlation between the predicted and the true hand displacement across the 7 alternative action sequences (displacements centred per branch group; pooled; Aonly on A, Bonly on B) is at least 0.5, and the action-blind models, which cannot respond to the alternative, are reported as controls. Branch drawer and block responses are reported through object probes and are **descriptive only**: the drawer branch effect is weak (about 0.006 m endpoint spread in contact branches over 8 steps) and the block effect is modest (0.014 m), so no gate is placed on object response.

G0 passes only if 1, 2 and 3 all hold. If G0 fails the compatibility programme is rejected; no hyperparameter or step-count change is permitted after seeing G0 results (an owner decision is required).

**G1 (forgetting exists).** Using the A_val horizon-3 masked error: `FT_A_error / Aonly_A_error - 1` (paired windows) is at least 25% as the seed-mean, with the interval lower bound above 10% and every individual seed above 10%. If forgetting is absent, the compatibility intervention is stopped and its scientific motivation reconsidered. No artificial constraint (smaller learning rate, extra steps, restricted layers) will be added to create forgetting. Controls reported: FZ and RP A errors; because FT has the same number of total steps as Aonly + B, no step-matched A-continuation control is run (its absence is a stated limitation: an increase could in part reflect noise or further training on a different distribution).

## 4. C reporting (descriptive in Stage 1)

All checkpoints are evaluated on C test, separately for drawer-moving, block-moving, placement and free windows, with the same metric and probes. Placement (novel containment) is reported separately from the reuse of drawer and block motion and is never combined with them. No C data are used for training or checkpoint selection in Stage 1.

## 5. Provisional future definitions (not executed in Stage 1)

- **Few-shot.** The primary few-shot condition is 20 episodes from the C few-shot pool (10 expert plus 10 noisy, five random subsamples). The 100-episode condition is dropped because the pool holds 60 episodes.
- **Routing.** Weights over modules are computed once per prediction origin from the pixel errors that each module made on the last 4 **observed** transitions before the origin, held fixed over the 3 open-loop steps, and never updated with predicted frames or any future observation. Phase routing is a labelled oracle control. Competing methods get the same number of modules (two) and the same routing opportunities, parameter count, training steps and data access; single-module methods use their one module.
- G2 to G4 keep the thresholds in the Round 33 report and remain provisional; the C-based criteria will be revised before any C-based run because C has been inspected.

## 6. Clarification added in Round 35 (no threshold or hyperparameter changed)

The episode-bootstrap intervals in section 2 resample **episodes within the three trained seeds**. They are conditional on those three trained models and do not include variation from re-training (initialisation and batch order). They therefore describe evaluation-sample uncertainty only; they are not evidence about a population of training runs. Per-seed values are always reported and preserved, and G1 additionally requires every seed above 10%. Conclusions are limited to the three trained seeds.

## 7. Round 37 addendum (locked before execution; no earlier threshold or result is changed or reinterpreted)

**Remaining conditions (as listed in section 1, unchanged):** FZ (Aonly, encoder frozen, B), RP (Aonly, B plus 16 of 64 per batch from a fixed 5% A buffer), Joint (scratch, A and B, 12,000 steps). 3 seeds, 6,000 steps per phase. **Supplementary control Acont:** initialise from each Aonly checkpoint and train a further 6,000 steps on A with a freshly reset optimiser (same procedure as FT). It separates forgetting caused by training on B from change caused by more training or the optimiser restart. Additional training: FZ 18,000, RP 18,000, Joint 36,000, Acont 18,000 = 90,000 steps.

**Comparisons (descriptive; no new gates):** retention of A (A_val horizon-3 masked error after the second phase), acquisition of B (B_val), free hand-motion windows, drawer-moving windows (A_val), block-moving windows (B_val), C windows (drawer-moving, block-moving, placement, free; descriptive, not blind). Paired comparison FT versus Acont on A error is reported, with per-seed values; no threshold is attached to it.

**Evaluation-only object-region analysis.** Within moving pixels (same mask as section 2), the error is split into an object region and the remainder (arm and background). Object region: drawer = pixels whose colour is green in the ground-truth frame or in the last context frame (G minus R above 25/255 and G minus B above 10/255, either camera); block = a disc of radius 4 pixels around the camera projection of the privileged block position at the last context frame and at the evaluated frame (fixed camera parameters read from the simulator, verified visually on one frame). The two cameras share one 64 by 64 grid in the error map, so a region pixel is an object pixel in either camera. Masks are never used in training. Object-region error is reported as improvement over copy-last inside the region and outside it; **regime and region pixel errors alone are not treated as proof of learned object dynamics**. The existing Aonly, Bonly and FT checkpoints are re-evaluated with this analysis (no retraining).

**Probe failure.** Investigated only through saved checkpoints and predictions (latent statistics, decoding of real versus predicted latents), with no new probe training and no architecture change; the report records whether the evidence supports any explanation.

**Interpretation guidance (not thresholds):** if replay preserves A while learning B, that is reported as a strength; if freezing preserves A at a cost to B, the trade-off is quantified; if Joint cannot learn both, capacity and objective design are examined before any mechanism is proposed.
