# Research strategy

## Current programme

Build one functioning autonomous manipulation system using released predictive models. Demonstrate and understand its behaviour, identify an observed consequential limitation, and test a focused improvement. Publication potential follows the evidence. A reproducible system and measured engineering results have standalone value.

- **P0.** Static readiness and execution planning for SmolWAM in LIBERO. Verify the actual policy and forecast interface, model inputs and operational costs. The [readiness report](assessments/smolwam_p0_readiness.md) records blockers and the proposed next decision.
- **Pre-P1.** Prepare and check the portable runtime, mocked execution and independently recoverable output path before any approved GPU execution.
- **P1.** With explicit approval, establish the pretrained autonomous baseline and preserve videos and structured outcomes from the bounded smoke set.
- **P2.** Observe successful and failed behaviour under a bounded exploratory protocol. Use predictions and timings to investigate specific observations. Preserve exploratory status and negative outcomes.
- **P3–P4.** Select an intervention because a meaningful behavioural limitation warrants it. Compare strong conventional and learned baselines, freeze the protocol, use independent matched conditions, report uncertainty and resource trade-offs, and separate explanations from measured outcomes.
- **P5.** Document and demonstrate the system and any measured improvement. Assess publication prospects and release rights with the owner.

Use disposable GPU execution and durable, portable artifacts. GCP is preferred where access and eligible credits are confirmed. Thunder is an execution alternative. Use IAM, Cloud Build, Artifact Registry, Compute Engine, Cloud Storage and Cloud Logging for the approved baseline. Prepare post-P1 BigQuery ingestion from preserved actual outputs. Add other managed services when they solve an identified workflow or analysis requirement. Owner approval governs execution and spend, and historical archived work stays closed.

## Historical methodology · Round 43

The following records the Round 43 reset for context. It describes the earlier JW01 programme. See the [retrospective](retrospective.md) for the subsequent Round 49 pause and archive.

**Round 43 reset.** The programme keeps its aim: predictive representation learning, knowledge reuse and autonomous behaviour. The methodology changes: start from an established world model that demonstrably plans toward goals (released JEPA-WM checkpoints, Push-T first, see `experiments/JW01/plan.md`) instead of developing another small predictive model from scratch. Small-model lines are closed: E01 (terminated), WM01-A, OC01 and LP01/LP02 (latent consistency objectives did not achieve functional interchangeability; latent similarity is not evidence of useful prediction; offset domination is neither necessary nor sufficient for failure; LP02 changes effective loss weighting and cannot isolate normalisation; the causes of LP01's failures remain unidentified).

**Order of work.** (1) Establish a working end-to-end planning baseline with the original planner settings and simulator-state success. (2) Only then ask how previously acquired predictive knowledge supports adaptation and reuse when goals or environments change; no intervention is chosen and novelty is not assumed. (3) Any contribution must improve a behavioural capability; representation analysis explains it.

**Rules.** No training, architecture work or paid compute without explicit approval; engineering checks are kept distinct from scientific evaluation; official planner settings are not weakened to obtain a success.
