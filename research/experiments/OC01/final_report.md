# OC01 — Offline continual predictive learning on the drawerpnp curriculum: final report (archived)

Status: **closed at Round 40** (branch `research/offline-compositional-predictive`, rounds 32 to 40). The physical-composition question was **not answerable on this curriculum** and is not pursued further. No compatibility mechanism was ever trained. This report summarises; per-round detail is in `round33_report.md` to `round39_report.md`, `stage1_protocol_locked.md`, `research/decision_log.md` and `stage1_results/`.

## 1. What was done

Compositional-Continual-Learning-Benchmark (arXiv:2609.22055, `mujoco-cpu` e5e4c27, released simulator and expert policies). Curriculum drawerpnp: A = drawer-open, B = pick-place, C = the composite. Data are expert, noisy and random trajectories, 64 px, cameras topview and front (the gripper camera and 128 px were dropped to fit memory: a declared departure), 7-d proprio, privileged state saved for evaluation only. Model: ~3.0 M-parameter conv encoder (128-d latent), MLP latent dynamics over 3 context frames with actions and proprio, conv decoder; open-loop rollout feeds back only predicted latents; loss = reconstruction + horizon pixel MSE + 0.1 proprio MSE; AdamW 1e-3, batch 64, 6,000 steps per phase, 3 seeds. Gates G0 (predictive learning is real) and G1 (fine-tuning forgets) were locked before execution (commit d3b4e6d); G2 to G4 stayed provisional.

## 2. Established findings

**Predictive learning (G0, passed, with disclosed caveats).** At horizon 3 the models beat copy-last by 53.4/56.0/48.0% (A, per seed) and 64.7/62.7/64.3% (B). Action conditioning helps in contact windows (A 15.6/15.2/3.7%, B 30.2/24.4/28.4% against matched action-blind models). Branch-correlation of predicted hand displacement from identical starting states: A 0.69/0.63/0.63, B 0.73/0.45/0.67. **Caveat accepted by the owner:** G0.3 was met on the seed mean; two per-seed shortfalls are preserved (A action-versus-blind seed 2 = 3.7%; B-only branch correlation seed 1 = 0.446). The weak drawer branch effect was disclosed at lock.

**Selective forgetting (G1, passed).** Fine-tuning on B raised A error by +56.7/60.3/48.0% (mean 55%, episode-bootstrap interval conditional on the three seeds 48.7 to 63.2). It is **selective**: arm and free hand motion survive (A free-motion improvement over copy-last 0.54 to 0.32), drawer-moving windows collapse (0.49 to 0.06), and in the drawer image region fine-tuned models do worse than copy-last even when the drawer is static (58 to 60% worse; 89 to 93% when moving). In the top camera the fine-tuned, frozen-encoder and B-only models draw no drawer at all (missing 99.8 to 100%).

**Established continual-learning methods (Round 37, 3 seeds).** Error ratios against the A-only model: fine-tuning 1.55, encoder freezing 1.67, 5% replay 0.96, joint training 1.02; B error against the B-only model: fine-tuning 0.93, freezing 0.97, replay 0.96, joint 1.13. **Replay at the tested buffer size (5% of A, a quarter of every batch) prevented the forgetting almost completely while B was learned as well as by the B-only model; I did not reduce the buffer, so nothing is known about where replay breaks.** **Freezing the first-task encoder did not help and forgot more than fine-tuning**, so encoder drift is **not necessary** for the forgetting in this architecture. This does not show that drift contributes nothing during ordinary fine-tuning (fine-tuning forgot less than freezing, so the encoder's adaptation may even have helped), and I did not test where the forgetting is localised. An A-continuation control (6,000 further steps on A) improved A (0.93), so the damage comes from training on B, not from extra training. Joint training learned both (no capacity problem at this scale).

**Latent discrepancy (observation, kept separate).** Predicted latents have 4 to 8 times the norm of encoded latents (rising with horizon) (about 12 to 13 against 2 to 3) and cosine of about 0.2 to 0.3 with them, yet decode to images better than copy-last. A Round 40 baseline-only check strengthened this: a ridge readout of observable image features (arm and drawer positions) trained on encoded latents fails on predicted latents (R² far below zero) even after unsupervised moment matching, while a readout trained on predicted latents recovers nearly the encoded-latent ceiling (for example arm x position R² 0.91 against 0.94). So the tested image-derived features (arm and drawer image positions) are **recoverable from predicted latents, in a different coordinate system**. This accounts for the Round 36 probe failure as a coordinate mismatch for those features. It establishes recoverability of the tested features only; it does **not** show that all physical information is preserved, and it says nothing about object positions. Whether it harms anything functional was not tested; it motivates the LP01 candidate.

## 3. Hypotheses that failed, and hypotheses that could not be adequately tested

| Hypothesis | Verdict | Basis |
|---|---|---|
| The model predicts better than copy-last, with action conditioning (G0) | Supported (seed-mean criterion) | Section 2 |
| Sequential training on B causes forgetting of A (G1) | Supported | +55% A error |
| Encoder drift is necessary for the forgetting (freezing should then prevent it) | **Failed** | Freezing 1.67 against fine-tuning 1.55; says nothing about drift contributing during fine-tuning |
| The apparent forgetting is only extra training | **Failed** | A-continuation improves A |
| Replay cannot prevent forgetting | **Failed at 5%** | Replay 0.96 of A-only error |
| The models learned object dynamics | **Could not be adequately tested** | Drawer displacement tracked from decoded images is at the noise floor (signal 0.9 px, floor 0.6 px at 64 px); no model, including A-only, beats copy-last at displacement |
| Existing models compose drawer and block knowledge on C | **Could not be adequately tested** | C branches have almost no containment interaction (1 of 20 groups near the drawer); A has no block and B no drawer; neither contains block–drawer contact; the composite law is absent from both primitive datasets; a three-number geometric rule gets 80 to 87% of resting classes right |
| A compatibility mechanism improves zero-shot reuse on C | **Never tested** | Not authorised; the curriculum cannot adjudicate it |
| Predicted latents lack the tested image-derived features | **Not supported** | Predicted-latent readouts recover those features near the ceiling (Round 40 check); preservation of all physical information was not tested |

Unreliable measurement: block position cannot be measured at 64 px in most carry windows (missing 56 to 86%); it is measurable in free-fall windows from the front camera at 128 px or more. The resting block is invisible from the front camera when the drawer is closed. Drawer motion over a 3-step window is at the noise floor at every resolution I tried; drawer configuration is measurable.

## 4. Why the curriculum is not a valid physical-composition test (Round 39)

A real, geometric physical dependency exists: across 1,200 matched starts (10 seeds, 6 hold points, 5 drawer openings, 5 release actions; identical hand trajectories, no penetration, zero divergence before first block contact at substep resolution) 63% of full-open versus closed pairs change the block's resting-height class and the final position differs by a median of 8.5 cm. But the primitives contain no information about it, a simple rule can reproduce much of it, the existing 64 px models cannot expose it, and the C data barely sample it. The curriculum therefore **cannot distinguish knowledge composition from sequential reuse**. This is a statement about the experiment, not evidence against composition.

## 5. Corrections and negative results (complete list)

- Round 35: the locked protocol's training total was 54,000 steps; the correct figure is 162,000 (seeds had been omitted). Corrected; thresholds unchanged. With the Round 37 control the executed total is 180,000 steps.
- Round 33: the first throughput script leaked ground-truth proprio into rollouts; replaced by one that feeds predicted proprio.
- The simulator ignored `reset(seed)`; layouts were made deterministic by seeding the layout generator, the first dataset was discarded.
- A resumed-run throughput display bug (112 it/s) and a report step that crashed without fine-tuning checkpoints were fixed; neither touched results.
- Round 36: G0.3 was met only on the seed mean (two per-seed shortfalls above), accepted by the owner with the shortfalls preserved.
- Round 38: I wrote that the block cannot be tracked by colour. **Wrong**: on real renders it is dark red (100, 0, 0) and a tight colour rule finds it. Corrected in Round 39; the substantive conclusion stands.
- Round 39: an early divergence artefact (28 of 1,200 pairs) was caused by sampling contacts once per action; at substep resolution it vanished.
- The C test data were inspected before any C gate, so every C result is exploratory; no gate beyond G1 was confirmed.
- Negative results kept: freezing failed; object-level measurement failed at 64 px; the composition question could not be tested; drawer branch effect was weak.

## 6. Resource accounting

| Item | Amount |
|---|---|
| Training steps | 180,000 on three seeds (G0 72,000; G1 18,000; Round 37: freezing, replay and the A-continuation control 54,000, joint 36,000), plus about 2,000 in the cloud dry run |
| Cloud (Thunder Compute, A6000, $0.35 per hour, per-minute billing) | Dry run 3 min 36 s (about $0.02); Round 36 two sessions 43 min 43 s (about $0.26); Round 37 43 min 21 s (about $0.25). **About $0.53 in total, computed from billable time, not read from billing**; the credit balance is not readable from the CLI. All instances deleted and verified |
| Local compute | Data generation about 4.6 core-hours (M1, 8 parallel workers, 35 minutes wall time, about 119,000 frames, 614 MB compressed); analyses in Rounds 38 to 40 a few CPU-minutes to about 15 CPU-minutes each |
| Preserved | 27 checkpoints and logs in `~/oc01_stage1_artifacts/` (outside the repository), the 26 data files (copied there in Round 40; SHA-256 in `stage1_results/data_sha256.txt`), checkpoint hashes in `stage1_results/checkpoint_sha256.txt`, all evaluation JSONs and figures in `stage1_results/` |
| Not run | Any compatibility-method training, replay-buffer sweep, held-out E01 manifest (kept sealed) |

## 7. Limits

Three seeds; intervals are conditional on those seeds; one architecture, one buffer size, one benchmark at 64 px with two cameras; C exploratory; region masks (green pixels for the drawer, a disc around the projected block) can include the arm; scripts hard-code scratchpad paths and are provenance, not packaged tools.

## 8. Follow-on

The latent-versus-pixel objective question (observation in section 2) is specified separately in `research/experiments/LP01/protocol.md` as an unapproved proposal; nothing in it has been run on new training data.
