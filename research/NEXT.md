# Next action

Updated 2026-12-10 (decision log Round 37). Historical decisions, round-by-round status and reasoning are in the [decision log](decision_log.md); this file states only the current state.

## Current state

- **E01 is terminated** as a method-development programme (owner decision, Round 26). Final record: [E01 final report](experiments/E01/final_report.md). H1 (protocol v0.2.3 §7) was **not tested**: neither supported nor rejected. The termination rests on insufficient expected scientific novelty and experimental feasibility, not solely on training failure.
- **The broader predictive-state-learning programme remains active.** No successor experiment is defined or authorised.
- Foundation (PR #1) and the M1 instrument (PR #3, merged `d0577f6`) are on `main`. The M2 readiness work, neural feasibility attempts (all failed), design audit, symbolic memory experiment (failed), Round 25 reassessment and the final report are archived in PR #4 ("E01 — Final research report and experimental archive").
- Authoritative documents: [proposal](proposal.md), [charter](charter.md), [E01 protocol v0.2.3](experiments/E01/protocol.md), [M1 report](experiments/E01/m1/report.md), [gate record](experiments/E01/results.md), [final report](experiments/E01/final_report.md), [Round 25 assessment](m2_round25_assessment.md).

## WM01 (pretrained world-model study)

- Feasibility (Round 28): [feasibility_report.md](experiments/WM01/feasibility_report.md). Conditionally feasible locally for inference only.
- **WM01-A executed once (Round 29) and closed: criterion not met.** Prospective model-side signals did not beat simple baselines (action magnitude, observable contact geometry), especially among contact interactions; a retrospective error signal ranked contacts better but below the declared margin. Report: [wm01a_report.md](experiments/WM01/wm01a_report.md). No repair, no follow-up, no transfer or property-identification claim. Archived in PR #5.

## Memory-based knowledge transfer (Round 30)

Assessment: [experiments/WM01/memory_transfer_assessment.md](experiments/WM01/memory_transfer_assessment.md). Recommendation: reject as a direction for now; one narrow evaluation-only candidate (memory-compatibility audit of a LeMémoire-style reader) on hold until code, checkpoints and a shifted-world suite are released. Cloud estimate about $10 to $50 on specialist GPUs (up to about $150), nothing purchased. WM01-A closed; scale 2 not selected retrospectively; no claim that LeWM lacks a damping representation.

## Continual compositional predictive representations (Round 31)

Assessment: [experiments/WM01/continual_compositional_assessment.md](experiments/WM01/continual_compositional_assessment.md). Recommendation: do not fund a method program now; one weak candidate (dynamics-anchored compatible encoder) is specified with thresholds. Strongest existing baseline (DreamerV3 + PackNet, BWT 1.0, FWT 23.9 on the benchmark averages) already nearly solves the published metrics at short curricula. Gate A (online RL baselines, about $200 to $850) was rejected by the owner in Round 32 as too expensive; the direction itself is not rejected (see the Round 32 decision log entry). The Zeva availability correction is recorded as an erratum in the Round 30 assessment. Archived in PR #5.

## Offline compositional predictive learning (Round 32)

Proposal: [experiments/OC01/offline_compositional_proposal.md](experiments/OC01/offline_compositional_proposal.md). Online-RL Gate A rejected; the direction is not. WM01 archived (PR #5 merged). Benchmark expert export smoke-tested locally; expert-only data confounds actions with state, so perturbed-expert data is required. ACWM-Phys not suitable as primary resource. Round 33: curriculum fixed to drawerpnp (A drawer-open, B pick-place, C compo-draweropen-pickplace); data prepared locally (about 119k frames, 614 MB, deterministic after a seeding fix); timing test 2.44 steps/s on M1 MPS; Stage 2 protocol and thresholds proposed in [round33_report.md](experiments/OC01/round33_report.md); awaiting owner approval. `tnr` works (no instances); Thunder MCP tools still not visible; nothing provisioned or bought.

Round 34: Stage 1 protocol (G0, G1) locked in [stage1_protocol_locked.md](experiments/OC01/stage1_protocol_locked.md); baseline code smoke-tested; cloud dry run prepared in [cloud_dryrun_plan.sh](experiments/OC01/cloud_dryrun_plan.sh) but not run; see [round34_report.md](experiments/OC01/round34_report.md). Awaiting owner approval of a dry run (at most $0.25). No scientific training run, no compatibility method.

Round 35: accounting corrected (162,000 steps; G0 72,000; FT 18,000); supervised A6000 dry run done, instance deleted and verified, about $0.02 spent; measured 33 to 35 steps per second, 1.47 GB VRAM; Stage 1 cloud estimate about $0.70 in total; see [round35_report.md](experiments/OC01/round35_report.md). Credit not readable from the CLI. G0 not started; awaiting review and approval.

Round 36: Stage 1 executed on a cloud A6000 (about $0.25, instances deleted, none remain): **G0 passed and G1 passed** (fine-tuning on B raises A error by 55%, seeds 48 to 60%; the loss is concentrated in drawer motion). Report: [round36_report.md](experiments/OC01/round36_report.md); results in `experiments/OC01/stage1_results/`; checkpoints in `~/oc01_stage1_artifacts/`. Caveats: two seed-level shortfalls in G0, object probes unusable on predicted latents, no step-matched control. FZ, RP, Joint and any compatibility method not run; next decision belongs to the owner.

Round 37: remaining baselines and the A-continuation control run (about $0.25; instance deleted and verified). **5% replay almost fully prevents forgetting while learning B; encoder freezing does not help (forgetting is in decoder and dynamics, not encoder drift); the forgetting is caused by training on B, not by extra training; joint training learns both.** The drawer region collapses in FT and FZ even when static (appearance) and more when moving (dynamics); probe failure explained by predicted latents living far off the encoder's latent manifold. No evidence yet justifies a new mechanism; open questions are where replay breaks and an object-level composition test on C. See [round37_report.md](experiments/OC01/round37_report.md). Next decision belongs to the owner.

Round 38: local object-level analysis (no training, no spend). **Drawer presence is measurable; drawer motion is at the noise floor (signal about 0.9 px, floor about 0.6 px), the block is not trackable by colour; no model beats copy-last at tracked drawer displacement. In the top view FT, FZ and Bonly draw no drawer at all (appearance forgotten). The current curriculum cannot separate composition from sequential reuse: C branches contain almost no containment interaction (1 of 20 groups) and no open-versus-closed alternatives.** Latent discrepancy kept as a separate observation motivating a pixel-versus-latent objective comparison (hypothesis only). Proposed next step: a data-only precondition study (matched open/closed-drawer block-release branches, distinct block colour or 128 px, tracker floor under a third of signal), not authorised. See [round38_report.md](experiments/OC01/round38_report.md).

Round 39: physical-composition precondition study (local, data-only, no spend). **The drawer-configuration dependency of block outcomes is real and geometric (1,200 valid matched pairs, no pre-contact divergence; 63% change resting-height class). It is observable only in free-fall windows at 128 px or more from the front camera; at 64 px the block is missing from most carry windows and the resting block is hidden from the front camera when the drawer is closed. A and B contain no block–drawer contact and no frame with both objects, so the composite law is absent from both; a three-number rule solves 80 to 87% of resting classes. Existing models are unsuitable. Recommendation: stop the composition investigation on this curriculum; keep the benchmark for the forgetting/replay results.** Round 38's claim that the block cannot be tracked by colour is corrected (it can, on real renders). See [round39_report.md](experiments/OC01/round39_report.md). Next decision belongs to the owner: close the composition thread, or commission a new curriculum (new project); the pixel-versus-latent objective comparison remains a separate candidate.

Round 40: **OC01 closed and archived** ([final_report.md](experiments/OC01/final_report.md); draft archival PR). New candidate LP01 proposed, **not approved, nothing trained**: [protocol](experiments/LP01/protocol.md) tests whether adding a latent prediction loss (same architecture and budget) makes predicted latents functionally interchangeable with encoded ones and improves downstream behaviour. A baseline-only evaluation shows a large gap: readouts fitted on encoded latents fail on predicted latents even after moment matching, while predicted-trained readouts reach the encoded ceiling (information present, coordinates differ). Estimated cost about $0.30 (cap $0.75) at measured A6000 throughput. Awaiting owner approval of the protocol and of the spend.

## Not authorised

- Any further WM01 experiment (repair or variant of WM01-A, probes, adaptation, PokeWorld, training) until the owner decides; any further E01 experiment, theory-note development, witness distillation, neural training or repair, paid compute, held-out evaluation, generator expansion.

## Next step

Owner decision on the direction of the broader programme. Open input: the Round 30 hold condition (re-check LeMémoire releases) and the dense prior art in WM01. The E01 record is the input to that decision; nothing is queued.
