# OC01 Round 37 — does established continual learning fix the forgetting?

## What we found (plain language)

1. **A small replay buffer fixes the forgetting almost completely.** Replaying just 5% of the drawer data (a quarter of each batch) while learning pick-place leaves drawer prediction at 0.96 times the error of a drawer-only model (1.03 times a model that simply trained longer on the drawer), while pick-place is learned as well as a pick-place-only model (0.96 times its error). In this two-task setting replay is a strong, adequate baseline.
2. **Freezing the encoder does not help at all.** The frozen-encoder model forgets the drawer even more than plain fine-tuning (1.67 times the drawer-only error against 1.55). So encoder drift is not necessary for the forgetting here. (Round 41 correction: this does not show that drift contributes nothing during ordinary fine-tuning, and it does not localise the forgetting.)
3. **The forgetting is real and not caused by extra training.** The A-continuation control (6,000 more steps on the drawer) improves drawer error slightly (0.93 times), so fine-tuning's error is 1.66 times the continued model's. The 55% increase seen in Round 36 is caused by training on pick-place.
4. **Joint training learns both**, with an expected cost: drawer error 1.02 times the drawer-only model, pick-place 1.13 times, using the same total number of steps split over two tasks. There is no capacity problem at this scale; joint training is not worse than replay on A but is worse on B.
5. **The forgetting hits appearance and dynamics both, and I cannot cleanly separate them.** In the drawer region of the image (green pixels), fine-tuned and frozen-encoder models do *worse than copying the last frame* even when the drawer is not moving (58 to 60% worse), and more so when it moves (89% to 93% worse) and in contact (116 to 120% worse). Failing to draw a static drawer means the appearance of the drawer was forgotten; the extra loss when it moves suggests dynamics are lost too. A model that never saw the drawer scores about the same (64%, 97%, 124% worse). Pixel errors in motion regimes alone do not prove learned object dynamics, and I do not claim that.
6. **The probe failure has a clear cause.** Predicted latents are 4 to 5 times larger than real encoder latents (norm 12 to 13 against 2.2 to 3.2), point in almost unrelated directions (cosine 0.18 to 0.26) and move 10 times farther per step than real latents do, yet decode into good images (error 0.0023 to 0.0038 against 0.0042 for copy-last). The dynamics and decoder work in their own latent coordinates that nothing ties to the encoder's, so a probe trained on real latents cannot read predicted ones. This explains the probe failure; it says nothing about whether predicted latents encode object position.

**Strongest opportunity the evidence supports (a question, not a method):** replay solves retention when 5% of old data may be kept. What is open is (a) where replay breaks (smaller buffers, no stored data), and (b) composition: no condition here has a test of using drawer and block knowledge *together* on C, which the single-module models cannot do and which the C pixel scores (dominated by arm motion) do not measure. Any new mechanism must beat replay under a constraint that disables it, and must show a C-level object result; the evidence does not yet justify a mechanism.

## Comparative results (horizon 3, improvement over copy-last, mean over 3 seeds; per-seed values in `stage1_results/round37/compare.json`)

| Condition | A all | A drawer-moving | A error vs Aonly | A error vs Acont | B all | B block-moving | B error vs Bonly |
|---|---|---|---|---|---|---|---|
| Aonly (after A) | 0.525 | 0.487 | 1.00 | 1.07 | 0.320 | 0.279 | 1.89 |
| Acont (A + 6,000 more) | 0.558 | 0.512 | 0.93 | 1.00 | 0.302 | 0.247 | 1.94 |
| FT | 0.265 | 0.059 | 1.55 | 1.66 | 0.665 | 0.626 | 0.93 |
| FZ (encoder frozen) | 0.209 | -0.027 | 1.67 | 1.79 | 0.650 | 0.602 | 0.97 |
| RP (5% replay) | 0.546 | 0.487 | 0.96 | 1.03 | 0.653 | 0.613 | 0.96 |
| Joint | 0.517 | 0.432 | 1.02 | 1.09 | 0.591 | 0.545 | 1.13 |
| Bonly | 0.224 | -0.012 | 1.64 | 1.76 | 0.639 | 0.601 | 1.00 |

Free hand-motion windows follow the same pattern (A free: Aonly 0.535, FT 0.324, FZ 0.277, RP 0.560, Joint 0.538, Acont 0.569; B free: FT 0.730, FZ 0.729, RP 0.722, Joint 0.671, Bonly 0.705). Hand motion is retained far better than drawer motion by FT and FZ (0.32 and 0.28 against 0.06 and -0.03), confirming that arm kinematics is the shared, robust part. Per-seed FT/Acont A-error ratios: 1.62, 1.66, 1.70; FZ 1.71, 1.76, 1.89; RP 1.02, 1.05, 1.01; Joint 1.04, 1.08, 1.16. RP's B error is within 3% of Bonly in the worst seed (1.00) and below it in two seeds (0.92, 0.97).

**Object region versus arm and background (evaluation-only masks, improvement over copy-last inside moving pixels):** drawer-moving windows, drawer region: Aonly 0.52, Acont 0.56, RP 0.47, Joint 0.42, FT -0.89, FZ -0.93, Bonly -0.97; arm and background in the same windows: Aonly 0.48, RP 0.49, Joint 0.44, FT 0.36, FZ 0.26, Bonly 0.29. The drawer region is where FT and FZ collapse; the arm largely survives. Static-drawer windows (A free), drawer region: Aonly 0.46, RP 0.47, Joint 0.48, FT -0.58, FZ -0.60, Bonly -0.64. The drawer occupies only 12 to 24% of the copy-last error, so overall scores are dominated by the arm, and block-region results (B block-moving, block region: FT 0.55, RP 0.54, Bonly 0.53, Joint 0.48, Aonly 0.26) track the arm results because the region includes the nearby gripper.

**C, descriptive only (not blind; single-module models; no routing):** all windows: RP 0.43, Joint 0.40, Acont 0.40, Aonly 0.39, FT 0.23, Bonly 0.19, FZ 0.16. Drawer-moving: Aonly 0.34, Acont 0.35, RP 0.35, Joint 0.32, FT 0.15, Bonly 0.13, FZ 0.07. Block-moving: RP 0.38, Joint 0.34, Aonly 0.27, Acont 0.23, FT 0.20, Bonly 0.17, FZ 0.13. Placement into the drawer: RP 0.48, Aonly 0.45, Acont 0.44, Joint 0.40, FT 0.34, Bonly 0.34, FZ 0.27. RP is highest everywhere except drawer-moving (tied), probably because it has seen both scenes in one model; the differences in placement are small and the placement windows are arm-dominated. Nothing here shows reuse of drawer and block knowledge on novel containment.

## Limits

- Three seeds, intervals not computed in this round (per-seed values given); differences between RP, Joint and Acont on A are small and within seed spread in places (for example RP A error ratio 0.88 to 1.01).
- The A-continuation control is a single design choice (fresh optimiser, 6,000 steps); it supports but cannot exhaust alternative explanations.
- Appearance versus dynamics remains confounded; the green-pixel mask can include arm occlusions, the block disc includes the gripper, and the shared two-camera pixel grid mixes views.
- The replay setting (5%, a quarter of each batch) is one point; Joint receives half as many steps per task as the single-task models.
- C was inspected before and is descriptive.

## Execution record

- Trained: FZ, RP, Acont (6,000 steps each) and Joint (12,000) for seeds 0 to 2: 90,000 steps; evaluated all seven non-blind conditions with the region analysis (21 evaluations); no compatibility method, no new architecture, no new probe training. Code unchanged except the locked region analysis and evaluation additions (commit 770f005, before the run).
- **Cloud spending (computed from billable time at $0.35 per hour, not read from billing):** instance created 12:17:18 CET, deleted 13:00:39 (43 min 21 s), about $0.25, within the $0.75 limit. Three `tnr status` calls after deletion returned an empty list. Cumulative OC01 cloud spend about $0.52. Credit not readable from the CLI; please read the balance (expected about $5.8).
- Preserved: all 27 checkpoints (now including FZ, RP, Joint, Acont) and logs in `~/oc01_stage1_artifacts/`, SHA-256 in `stage1_results/checkpoint_sha256.txt`; evaluation JSONs, comparison table, probe diagnosis and example figures in `stage1_results/round37/`.
- The stale 54,000-step total in the locked protocol was corrected to 162,000 (arithmetic only); the Round 37 addendum was locked before execution.
