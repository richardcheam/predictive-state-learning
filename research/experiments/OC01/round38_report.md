# OC01 Round 38 — object-level knowledge composition (local analysis, no training, no paid compute)

## Answers to the decision requirement

1. **Is object-level evaluation reliable?** Only partly. Presence of the drawer in a decoded image is measurable reliably. Drawer *motion* is not: the validated tracker's noise floor is about the size of the signal. The block cannot be tracked by colour at all. I did not build anything more elaborate, as instructed.
2. **Do existing models demonstrate composition?** No. Nothing here can show it, for or against.
3. **Do replay and joint training leave a meaningful unresolved failure?** Not one this evidence can establish. Replay and joint matched Aonly/Bonly on the pixel metrics (Round 37). At the object level, no model including Aonly beats copy-last at tracking drawer displacement, so the object-level question is unresolved by measurement limits, not shown to be a model failure.
4. **Strongest supported question:** Does the model's prediction of object-level consequences (not arm pixels) change correctly when the other object's state changes, in a setting where that consequence is large enough to measure? The current curriculum cannot ask this.
5. **Can the curriculum separate composition from sequential reuse? No, stated explicitly.** C episodes are an opening phase followed by a pick-place phase. Each phase resembles one primitive. Interaction between the two mechanisms occupies few frames, and the matched-start branches contain almost none (below).

## Measurement validation (real observations against simulator ground truth, A_val and B_val)

Method: drawer = centroid of green pixels per camera, with the thresholds fixed in Round 37 on A frames; cameras kept separate; displacement over the 3-frame horizon. Camera projection of privileged drawer position used as truth (evaluation only).

| Measure | Top camera | Front camera |
|---|---|---|
| Missing-drawer rate, real frames | 0.0% | 0.0% |
| Displacement correlation with truth, x / y | 0.99 / 0.83 | 0.98 / 0.75 |
| Slope, x / y | 1.04 / 0.47 | 0.88 / 0.17 |
| Residual noise (rms px) | 0.56 | 0.11 to 1.0 |
| Static-drawer noise floor (rms px) | 0.59 | 0.11 |
| True 3-step drawer displacement in drawer-moving windows (median / mean px) | 0.72 / 0.90 | 0.05 / 0.25 |

On real images the tracker works, but the signal (about 0.9 px) is about 1.5 times its noise floor (about 0.6 px) in the top camera, and the front camera sees the drawer move less than a tenth of a pixel in most windows. So displacement is barely resolvable even on real frames; on blurry predicted images it is worse. Block: the block's colour is indistinguishable from the red arm in the pixels around it (mean RGB near block 141,37,36 against 140,36,35 elsewhere on red, top camera), so no colour tracker is possible and I did not apply one to predictions. Block position would need higher resolution, a distinct block colour or segmentation rendering, none of which exist in the stored data.

Methodological note: the tracker thresholds were frozen from Round 37 before any C prediction was scored, and I changed nothing after seeing C predictions. Validation used A_val, not C. The B_val check used a sample of 3,000 frames. Displacement pairs straddling episode boundaries were not removed (a small fraction).

## Results on predictions (decoded images, tracked drawer; per-seed values in `stage1_results/round38/`)

- **Presence (missing-object rate, top camera, no pixel passes the green threshold):** FT 99.9%, FZ 100%, Bonly 100% on A; 100%, 99.8%, 100% on C. Aonly 0.6%/0.4%, Acont 0.3%/0.3%, RP 1.6%/4.6%, Joint 1.8%/7.6%. This sharpens the Round 37 pixel finding: after fine-tuning or freezing, the drawer is not drawn at all in the top view. That is forgotten appearance and nothing more; it says nothing separate about dynamics. In the front camera the drawer is partly drawn (missing 27 to 57%). Missing predictions were scored as zero displacement, never excluded.
- **Displacement, improvement over copy-last (top camera, drawer-moving windows, A):** Acont −0.32, RP −0.45, Aonly −0.57, Joint −0.81, FT/FZ/Bonly about 0 (no drawer to track). Negative everywhere: predicted drawer displacement is farther from truth than predicting no motion. Correlation with true displacement is weak: A top Aonly 0.42/0.38/0.01, Acont 0.40/0.36/0.27, RP 0.32/0.30/0.27, Joint 0.26/0.21/−0.11; C top 0.09 to 0.32; front camera near zero.
- **Reading:** the Round 37 drawer-region pixel gains (about 0.5 over copy-last) coincide with weak and sometimes wrong drawer displacement. The pixel gain therefore reflects drawer appearance, blur-free texture and arm-adjacent pixels more than accurate motion, as the Round 37 caution suggested. I cannot say the models learned no drawer dynamics, since the floor is high; I can say the evidence does not show it. Seed 2 of Aonly (corr 0.01) and Joint (−0.11) show how unstable it is.
- Spurious motion is large (1.2 to 1.4 px per window against 0.9 px true), so the measurement is dominated by prediction jitter and arm occlusion, and negative scores must not be read as large genuine errors either.

## Does containment require both primitive tasks? (privileged state, evaluation only; exploratory)

- Expert C frames with the block near the drawer in the xy plane: the drawer had already moved at least 3 cm in all 2,177 of them (closed bin empty); the noisy set agrees (101 frames, none closed). So containment at task level depends on the drawer having been opened, which is a sequence dependency.
- That is not yet a physical-mechanism dependency. Whether the drawer configuration changes the consequences of alternative block actions requires matched alternatives from the same state with the drawer open versus closed. The C branch data do not contain them: of 20 branch groups, 8 start with the hand near the block, 1 with the block also near the drawer. Block end-position spread across alternative actions was 0.058 (mean over all hand-near-block groups; units are metres), drawer spread 0.003. So the branches carry block motion but essentially no containment interaction, and I cannot test the question with them. This is a data limitation, reported as such.

## Replay and joint against single-task models

Round 37 pixel results stand: RP and Joint retain A and acquire B. At the object level the comparison cannot discriminate: all models are within the noise floor on displacement; the only clear difference is presence, where the top-view drawer is gone for FT/FZ/Bonly and present (1 to 8% missing) for Aonly/Acont/RP/Joint, with Joint slightly worse on C (7.6%). Differences between RP and Joint on C (pixel: RP 0.43, Joint 0.40) remain exploratory, C was inspected before, and nothing measured here shows either composing mechanisms. I do not assume single-module models cannot compose; this analysis simply cannot test it.

## Latent-space observation (kept separate)

Predicted latents have 4 to 5 times the norm of real encoder latents (about 12 to 13 against about 2 to 3), cosine about 0.2 with encoded latents of the same frames, and still decode into images better than copy-last. That is recorded as an observation. It does not prove the cause of the probe failure and does not show that predicted latents lack physical information, since predicted latents were never fed to a trained-for-that probe. It does motivate a future comparison of pixel-predictive against latent-predictive objectives (where the predictor is trained to match encoder latents), because in a pixel objective the encoder, dynamics and decoder can drift into private coordinates. This is a hypothesis for the owner, not a result of this round.

## Concrete next experiment (justified, data-only first, not authorised)

**Precondition study, local, no model training:** (1) generate matched-start C branches from states with the block above the drawer, with the drawer open versus closed and several alternative block-release actions; check with privileged state that drawer configuration changes the block's outcome (resting on the lid versus inside). (2) Render those branches with a distinct block colour or at 128 px and verify, as here, that block and drawer position are trackable with a noise floor under a third of the signal. Only if both hold, evaluate existing Aonly/Bonly/RP/Joint checkpoints on whether predicted block outcome depends on drawer state. If either fails, composition cannot be tested in this benchmark with these cameras and the evidence points to a different curriculum, not a different model. The latent-versus-pixel objective comparison is a separate candidate for a later round.

## Limits

- Three seeds, descriptive, no confidence intervals; C was inspected in earlier rounds and is exploratory.
- The drawer tracker is a green-pixel centroid at 64 px; the front camera sees almost no drawer motion.
- Block tracking was not attempted beyond a colour check; the privileged-state physics counts use my own near-drawer threshold (0.12 m) and are descriptive.
- Scripts hard-code scratchpad paths for data and checkpoints; they are provenance, not packaged tools.

## Execution record

Local only: validation, tracking over A_val and C_test predictions of 7 conditions by 3 seeds (a few CPU-minutes), physics checks. No predictive-model training, probe training, replay sweep or paid compute. Outputs in `stage1_results/round38/`; scripts `oc01_r38_*.py`.
