# OC01 Round 33 — data preparation and feasibility

Status: data preparation and an engineering timing test only. No scientific training, no compatibility mechanism, no cloud instance, no purchase. Held-out C test seeds (30000 to 30299) were used only for the data audit below, never for model training or selection.

## 1. Verdict

The curriculum is suitable. Use **drawerpnp**: A = `drawer-open-v3`, B = `pick-place-v3`, C = `compo-draweropen-pickplace`, with data, determinism and action-coverage checks passed after one fix. Zero-shot C reuse is a well-posed measurement. The timing test shows local training is slow (2.4 steps per second on the M1), so the full Stage 2 grid belongs on a rented GPU if the owner approves, and the cloud figure is an unmeasured estimate. A Stage 2 protocol with quantitative thresholds is proposed below.

## 2. Task definitions and curriculum choice (from the released code, chosen before any model was trained)

| Suite | Why rejected or chosen |
|---|---|
| reach, then grasp, then pick-place | Reach is a sub-skill of pick-place's motion; B would partly teach A. Not complementary. |
| pnpblock (red block, green block, stack) | A and B teach the same capability and differ in colour only. C adds stacking, which neither teaches. The owner said colour is not composition. Rejected. |
| pnpboxclose (pick-place, box-close) | Lid pick-up overlaps with pick-place grasping, so B partly teaches A. Rejected on structure (not verified from data). |
| **drawerpnp (drawer-open, pick-place, composite)** | Chosen. |

Verified facts for drawerpnp (task XML and environment code):
- **Complementary mechanisms.** A has an articulated drawer and no block; B has a free cylinder and no drawer. In the generated data A has 0% block motion and B has 0% drawer motion, so neither primitive contains the other's capability.
- **Same object in B and C.** `objGeom` is the same red cylinder (size 0.02, mass 0.75, identical friction) in `sawyer_pick_place_v3.xml` and the composite XML. The README calls it a "cube"; it is a cylinder. No object-perception confound.
- **Layout ranges.** Block start ranges in C (x 0.05 to 0.25, y 0.5 to 0.8) lie inside B's (x 0.0 to 0.25, y 0.5 to 0.8). Drawer starts in C (x -0.4 to -0.2) lie inside A's (-0.4 to 0.4). C is not extrapolating over starting layouts.
- **What is new in C.** The scene contains both objects, and the block is placed into the opened drawer, a containment interaction present in neither A nor B. The observation's "object" slot in the released 39-d vector switches from handle to block mid-episode, so that vector is not used as a uniform target.

Evidence that C measures composition (privileged simulator state, audit only; fractions of transitions):

| Data | drawer moving | block moving | hand near block | hand near handle | block near drawer | both moving |
|---|---|---|---|---|---|---|
| A train | 12.4% | 0.0% | 0.0% | 16.7% | 0.0% | 0.0% |
| B train | 0.0% | 44.8% | 45.8% | 0.0% | 0.0% | 0.0% |
| C test, expert | 17.3% | 27.6% | 42.2% | 12.0% | 13.8% | 0.0% |
| C test, noisy | 21.5% | 14.7% | 13.4% | 16.5% | 0.5% | 0.5% |

C expert contains both A-like and B-like regimes plus a novel placing-into-drawer regime (about 14%). **C noisy contains almost none of the novel regime (0.5%) and a 4% success rate**, so it mainly tests separate reuse of A-like and B-like dynamics. Stage 2 will report error per regime and treat C-expert as the primary composite set. Drawer and block never move at the same time, so the composite measures sequential composition, not concurrent interaction.

## 3. Data (final set, deterministic collector)

Generated with the unmodified released CPU simulator (`mujoco-cpu` branch, commit e5e4c27) and released expert policies, through `oc01_collect.py`. Two cameras (topview, front) at 64 by 64 plus 7-d proprio; this **drops the benchmark's gripperPOV camera and uses 64 px instead of 128 px**, a declared departure to fit memory and time. Privileged state (hand, gripper, block, drawer positions) is saved separately for evaluation and audit only.

| Split (disjoint seed ranges) | Episodes | Transition frames |
|---|---|---|
| A train: 240 noisy, 100 expert, 60 random | 400 | about 30,300 |
| B train: same mix | 400 | about 30,600 |
| A val, B val (40 noisy + 20 expert each) | 120 | about 8,000 |
| C test: 100 expert, 100 noisy | 200 | about 35,000 |
| C few-shot pool (40 noisy + 20 expert), C few-shot validation (20 noisy) | 80 | about 15,800 |
| Branches: A 40 seeds, B 40, C 20, 7 alternatives each | 100 base seeds | 700 short branches |

Total about 119,000 transition frames, **614 MB compressed** (about 1.5 GB of uint8 images in memory for A and B training). Generation took about 35 minutes of wall time with 8 parallel workers on the M1 (about 4.6 core-hours; the machine slept during the final re-run, so its wall time is not meaningful).

Perturbed policies, all from the released expert code: **expert** (no noise), **noisy** (Gaussian noise of 0.3 on the expert action, plus random 3 to 8 step segments started with probability 0.06 per step), **random** (smooth random actions, 100 steps). Expert-only data are retained as separate files. Success rates: expert 86 to 100%; noisy A 55 to 73%, B 33 to 45%, C 0 to 4%.

**Defect found and fixed.** The released code's `reset(seed=...)` is ignored and the layout is chosen by an unseeded generator, so the same seed gave different layouts and replays diverged at step 0. My first data set (not used) and its branches were therefore unreproducible and invalid for matched starts; I discarded it and regenerated everything after seeding the environment's generator. Replaying the same actions now reproduces the privileged states exactly (maximum difference 0.0 for 9 seeds across the three tasks; the audit script reports "rerun_identical: false" for A and B only because `np.array_equal` treats NaN placeholders as unequal, and the image/state comparison with NaNs replaced was identical).

## 4. Action coverage

- **Action-state confounding is real in expert data.** Mean standard deviation of the xyz action among the 10 nearest states (hand pose): expert A 0.20, B 0.30; noisy A 0.42, B 0.41; random about 0.31. Perturbation roughly doubles within-state action variety.
- **Contact regimes.** Random actions almost never reach contact (hand near block 1%), so they only cover free motion. Noisy expert data cover contact (B: hand near block 46% and block moving 45% overall; A: hand near handle 17%).
- **Matched starting states with alternative actions.** Each branch point has 7 continuations (zero action, 5 random constant actions, the original expert continuation) from an identical replayed state; half the branch points are in contact, half are free (contact is defined with privileged state, audit only). The original-continuation branch reproduces the base episode exactly. Outcome differences: the mean endpoint spread of object positions across alternatives is 0.006 (A), 0.014 (B), 0.025 (C) m in contact versus 0.000 to 0.002 in free space, and the hand endpoint spread is 0.06 m. Actions therefore change outcomes. The drawer effect in A is small (0.006 m) over 8 steps, so A has weak branch evidence.
- Remaining limitation: random alternatives rarely cause large object motion, so action-dependent object responses are only modestly stressed.

## 5. Evaluation interface (Stage 2 design)

1. **Primary (no privileged state, no latent comparison across encoders):** open-loop prediction of future **pixels** (both cameras) at horizons 1 and 3, scored as pixel MSE restricted to a motion mask computed from the ground-truth frame difference, and prediction of future **proprio** (hand position, gripper opening; proprio is an agent input, not privileged). Every condition produces pixel and proprio predictions through its own decoder, so numbers are comparable even when encoders drift. A single shared decoder with the same capacity is used in all conditions and trained under that condition's own rule.
2. **Secondary, evaluation-only probes:** an MLP readout of block position and drawer position from detached latents (stop-gradient; gradients never reach the encoder or predictor), trained on a fixed probe-training split of the same size and budget for every condition. In zero-shot C evaluation probes are trained only on A and B data. Probe error on real-frame latents is reported as each condition's floor, so probe error is not counted as dynamics error.
3. **Regime stratification:** privileged labels (drawer moving, block moving, block near drawer, free motion) are used for scoring only.
4. **Oracle control:** a model fed privileged state, labelled as such, never used for selection or comparison of the method.
5. **Geometric similarity:** alignment residual (CKA or Procrustes between encoder snapshots) is reported as a diagnostic and never as a success criterion; a control with the alignment map shuffled is included.

## 6. Reusing earlier modules on C without privileged routing

Per-task dynamics modules (A, B) are frozen after their task. On C the prediction is a mixture of module outputs with weights proportional to exp(minus tau times the pixel error that each module made on the last 4 observed transitions), computed online from observed frames only (no labels, no future information, fixed tau chosen before any run). At zero-shot nothing is trained on C. At few-shot a learned gate is trained on the identical C few-shot data and step budget for every condition. Controls: simulator-phase routing (labelled oracle), uniform average of modules, and single-module (A-only, B-only) predictions.

## 7. Zero-shot versus few-shot

- **Zero-shot:** no C observation is used for training, hyperparameters or model selection (selection uses A and B validation sets only; C few-shot and test seeds are disjoint).
- **Few-shot:** identical adaptation data (20 and 100 episodes from the C few-shot pool, 5 seeds of subsampling) and step budget for every condition, selection on the C few-shot validation episodes.

## 8. Measured training throughput (engineering test; not scientific)

Minimal pixel predictor, about 3.0 M parameters (conv encoder, MLP dynamics over 3 context frames with actions and proprio, conv decoder), batch 64 windows of 6 frames, 3-step open-loop loss, data in memory:

| Device | Steady steps per second | Samples per second | Memory |
|---|---|---|---|
| M1 MPS | 2.44 (434 steps in 180 s) | 156 | about 2.5 GB MPS, 0.75 GB RSS, 1.5 GB of images on device |
| M1 CPU | 0.50 (60 steps in 121 s) | 32 | 0.83 GB RSS |

Total training time used: about 5.3 minutes under the 10-minute cap (including a discarded 20 s first run during data generation). Losses fell (first 0.055, last 0.007 on MPS) but are not used for anything.

**Runtime estimates (labelled).** The proposed grid is 8 conditions by 3 seeds with 6,000 steps per task phase (12,000 steps per run, about 7 epochs over the A and B windows), plus few-shot and probe fits, roughly 25 to 40 hours on the M1 MPS (measured rate, 24 runs). On a rented RTX A6000 at the **unverified** $0.35 per hour (pricing page, checked 2026-12-11) and an **assumed** 15 to 40 steps per second (not measured; no instance has been created), the grid is 2 to 5 hours, about $0.70 to $1.75, plus setup, data upload (about 0.6 GB) and a 100 GB disk included in the price; under $5 is plausible but the throughput must be measured in a dry run of at most 10 minutes (about $0.06) before committing. Thunder Compute's `tnr` CLI works for status (no instances), but its `create --help` crashes, so the create flags are unverified. A single-seed local pilot of 5 conditions at 3,000 steps per phase is about 3.4 hours on the M1.

## 9. Proposed Stage 2 protocol (to be locked before any run)

**Hypothesis.** A compatibility mechanism improves zero-shot C error over first-task freezing, fine-tuning and replay at matched capacity and total training exposure, without regressing A.

**Conditions (matched parameter count and total steps):** (1) joint A+B reference, (2) first-task freezing, (3) fine-tuning, (4) replay (5% of A), (5) compatibility method (predictor-based feature distillation plus backward-compatible loss, two published variants, specified at lock time), (6) matched-capacity from-scratch model on C (few-shot only), (7) oracle state-input control, (8) module ablations (A removed, B removed, shuffled alignment). 3 seeds.

**Quantitative thresholds (proposed; mine, for owner revision before any run).** Error means motion-masked pixel MSE at horizon 3 unless stated; confidence intervals are 95% bootstrap over seeds then episodes.
- **G0, working baseline:** the joint A+B model beats copy-last-frame by at least 20% on A and B validation (motion-masked), and action-conditioning beats action-shuffled by at least 10% on the contact regime. Otherwise reject.
- **G1, forgetting exists:** fine-tuning raises A error after B by at least 25% relative to after A (CI lower bound above 10%). Otherwise there is nothing to fix; reject.
- **G2, compatibility:** the method's A-error increase after B is at most half of fine-tuning's and no worse than replay's, while B error stays within 10% of fine-tuning's.
- **G3, zero-shot reuse:** on C-expert, method error is at most 0.90 times the best of {freeze, fine-tune, replay} (CI excluding 1.0), **and** removing the A module raises error on drawer-moving frames by at least 10% and removing B raises error on block-moving frames by at least 10% (the method really uses both).
- **G4, few-shot:** with 20 C episodes the method is at most 0.90 times the matched-capacity scratch model (CI excluding 1.0).
- **Controls:** shuffled alignment loses at least half of the G3 gain; probe floors reported.
- **Rejection:** reject if G0 or G1 fails; reject the method if G3 fails; report a negative result and stop (no repair cycles).

## 10. Closest prior art and novelty

Unchanged from Round 32: backward-compatible training, CaSSLe-style predictor distillation, continual world-model forgetting studies (2612.13298) and the benchmark (2609.22055). The contribution would be an offline, observable-interface test of functional reuse on a held-out composite; a new method claim is weak, and a comparative result is the likely outcome.

## 11. Requests for approval

1. Approve the protocol and thresholds (with any edits) so I can lock it before implementing the compatibility variants and the full conditions.
2. Choose local pilot (about 3.4 h, one seed, five conditions) or a 10-minute paid dry run on an A6000 to measure real throughput (about $0.06, within the $6.34 credit; no instance exists yet and nothing has been purchased).
