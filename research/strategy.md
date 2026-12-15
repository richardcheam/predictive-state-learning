# Research strategy

## Long-term objective

Develop autonomous systems that can use multimodal perception, predictive representations, persistent physical knowledge and latent-space reasoning to make better physical decisions. The objective survives changes in architecture, training and the state of the art. Robotic manipulation is the current practical setting. A reproducible working system has standalone value. Publication and novelty claims require evidence.

## Literature before decisions

The assistant proposing a direction, platform, protocol freeze, interpretation, intervention or publication owns a proactive freshness check. Start from the registry, independently search current papers and alternative terminology, cited and citing work, revisions, benchmarks and actual releases. Check whether a stronger baseline, a simpler explanation or an already implemented control changes the decision. Owner suggestions are supplementary. Do this before committing to a design, including after successful work. Never use an experimental failure as the trigger required to begin.

Append a dated change record with primary locations and reading depth, implementation pins and rights where known, contrary evidence, what can be reused, what remains untested and what changed or stayed fixed. Bound the work to consequential uncertainties. Hand off unresolved checks rather than reopening the whole field. [Q1 is a worked example](platforms/contactworld/qualification_sources.md#15-december--pre-decision-update).

## Cumulative research landscape

Maintain these records together. Extend the relevant assessment with dated changes and preserve earlier decisions, negative results and uncertainties.

- [Physical knowledge assessment](assessments/physical_knowledge.md) and [source ledger](assessments/physical_knowledge_sources.md) compare active identification, late goals and selective revision. Consider vision, touch, proprioception and environmental audio as physical evidence. Speech or text may supply a goal. Require a demonstrated benefit from each additional modality.
- [Foundational synthesis](study/07_scientific_synthesis.md) and [programme retrospective](retrospective.md) cover the relationship between prediction, decision sufficiency, physical evidence and reuse. For each opportunity, identify which information could change a consequential action and when it is available.
- [Documented world-model failures](assessments/documented_wm_failures_2026-12-12.md) distinguish observed failures from explanations such as calibration. Check conventional explanations before attributing behaviour to learned representations.
- [Cumulative prior art](assessments/smolwam_prior_art_2026-12-13.md) covers monitoring, recovery, adaptation and action–prediction coupling. [Compression assessment](assessments/decision_preserving_predictive_compression_2026-12-14.md) compares compact predictive approaches. Generic capability labels alone cannot establish novelty.

Assistants conduct the literature work independently. For each approved assessment, record search date, queries, sources, coverage gaps and relevant foundational and recent work. Follow citations in both directions. Check primary papers, implementations and evaluation conditions. Record versions, sections, reading depth, contrary evidence and what changed. Compare the strongest approaches under equivalent observation, feedback, data and compute budgets. Classify each relevant method by its potential for reuse, competitive baseline value and evidence about the limitation. Explain why any remaining gap matters.

## Component inventory

Use the [dated component registry](component_registry.md) for version history and mandatory primary-source checks before recommendations, major architecture selection, protocol freeze and publication. The table below summarizes demonstrated capabilities. Historical validation alone establishes no current ranking.

| Component | Demonstrated use | Boundary |
| --- | --- | --- |
| [SmolWAM and LIBERO](platforms/smolwam/p1_result_2026-12-13.md) | Autonomous reference controller, two camera views and aligned native forecasts | Joint prediction does not establish arbitrary action-conditioned simulation |
| [Branching and automatic evaluation](platforms/smolwam/branching_l4_result_2026-12-14.md) | Reset-and-prefix replay, contact checks, matched branches, predicate traces and official outcomes | Replay verified in the pinned L4 environment. [G4 numerical parity failed](platforms/smolwam/branching_capacity_result_2026-12-14.md) |
| [General GCP workflow](platforms/gcp_workflow.md) | [Validated example](platforms/smolwam/branching_l4_result_2026-12-14.md) of private regional compute, bounded lifetime and independent recovery | Recheck capacity, security and gross costs under each authorization |
| [Experiment analytics](platforms/smolwam/analytics/README.md) | Reproducible batch ingestion of P1 records | Scientific evaluation remains independent of the warehouse |

Prefer validated components where they meet requirements. Record missing capabilities and evidence of compatibility before proposing replacements. Concentrate original work on the unresolved behaviour.

## Opportunity assessment and roadmap

[15 December · after Q1](assessments/post_q1_direction.md). Prioritize evidence of actual position and orientation errors under variable load and flexible goals. Classical feedback remains a credible sufficient solution. This is a problem ranking only. Retain the prior analytical no-go and all empirical closures.

P1 established a working baseline. [P2-A](assessments/smolwam_p2a_closeout_recommendation.md) closed with descriptive observations and inconclusive scientific review. Recurrence, warning usefulness and intervention efficacy remain unmeasured. The [branching screen](assessments/smolwam_branching_closeout_2026-12-14.md) closed with a negative feasibility result. All eight phase-aligned starts succeeded under every branch. The success ceiling left no evidence of improvement headroom for the frozen alternatives. Timing differences remain descriptive. Predictive ranking, counterfactual reasoning and decision-preserving compression remain untested.

**P3 is unselected.** Before proposing implementation or an experiment, document the following in the relevant opportunity assessment.

1. Identify a consequential behavioural limitation, its observed frequency or severity, the evidence that it exists and the connection to the long-term objective. Explain what resolving it would change.
2. Compare the closest foundational and recent methods, including conventional solutions, strong learned baselines and reusable components. State competing explanations and the strongest evidence against the opportunity.
3. Show why the environment requires the target capability. Identify shortcuts and controls that would expose them. Establish meaningful behavioural headroom from existing evidence and address selection effects, ceiling effects and measurement validity.
4. Name the uncertainty a proposed test would resolve, the decision its result could change, the primary behavioural outcome, controls, resource estimates, stopping rules and disconfirming conditions. Explain why the decision merits the cost even if execution is technically rigorous. Record missing evidence explicitly and defer implementation proposals while prerequisites remain unresolved.

If Richard selects and authorizes a direction, P3 addresses one demonstrated limitation. P4 freezes the method and evaluates matched independent conditions with uncertainty estimates, ablations and resource comparisons. P5 preserves demonstrations, reproducible records and appropriately qualified scientific conclusions. Each stage requires its own applicable approval.

## Historical methodology · Round 43

The following records the Round 43 reset for context. It describes the earlier JW01 programme. See the [retrospective](retrospective.md) for the subsequent Round 49 pause and archive.

**Round 43 reset.** The programme keeps its aim: predictive representation learning, knowledge reuse and autonomous behaviour. The methodology changes: start from an established world model that demonstrably plans toward goals (released JEPA-WM checkpoints, Push-T first, see `experiments/JW01/plan.md`) instead of developing another small predictive model from scratch. Small-model lines are closed: E01 (terminated), WM01-A, OC01 and LP01/LP02 (latent consistency objectives did not achieve functional interchangeability; latent similarity is not evidence of useful prediction; offset domination is neither necessary nor sufficient for failure; LP02 changes effective loss weighting and cannot isolate normalisation; the causes of LP01's failures remain unidentified).

**Order of work.** (1) Establish a working end-to-end planning baseline with the original planner settings and simulator-state success. (2) Only then ask how previously acquired predictive knowledge supports adaptation and reuse when goals or environments change; no intervention is chosen and novelty is not assumed. (3) Any contribution must improve a behavioural capability; representation analysis explains it.

**Rules.** No training, architecture work or paid compute without explicit approval; engineering checks are kept distinct from scientific evaluation; official planner settings are not weakened to obtain a success.
