# Predictive State Learning

How can learned representations preserve information from past experience that is needed for future interactions, even when the eventual objective is not known during representation learning?

This is an exploratory research project in predictive representation learning, partial observability and decision-making. No novel architecture or scientific contribution is claimed.

## Status

**Experimentation is paused** (since Round 49, 2026-12-12), and nothing is queued. The most recent work was a foundations study (S01–S07) and a problem-first collection of documented world-model failures. For the current state, see [research/NEXT.md](research/NEXT.md). For the programme summary, see the [retrospective](research/retrospective.md). AI collaborators should start with [AGENTS.md](AGENTS.md).

## Research record

- [Next action](research/NEXT.md): current state and what is authorised.
- [Programme retrospective](research/retrospective.md) and [experiment registry](research/experiments/README.md): every experiment, its outcome, final report and PR.
- [Study notes S01–S07](research/study/README.md) and [assessments](research/assessments/): the latest is [documented world-model failures](research/assessments/documented_wm_failures_2026-12-12.md).
- [E01 final report](research/experiments/E01/final_report.md): established findings, failed feasibility attempts, unresolved questions, lessons, preserved artefacts and limitations.
- [Decision log](research/decision_log.md): cumulative decisions from Round 1 to the present (append-only).
- [Research charter](research/charter.md) and [proposal](research/proposal.md).
- [Literature register](research/literature_review.md).
- [E01 protocol v0.2.3](research/experiments/E01/protocol.md); [Round 6 diagnostic specification](research/experiments/E01/round6_diagnostic_spec.md); [M1 gate record](research/experiments/E01/results.md) and [M1 report](research/experiments/E01/m1/report.md).
- M2 and later: [readiness assessment](research/m2_readiness.md), [neural design audit](research/m2_neural_design.md), [predictive objective design note](research/m2_predictive_objective_design.md), [Round 25 assessment](research/m2_round25_assessment.md).
- Reviews: [PR #1 review](research/reviews/2026-12-09_pr1_e01_review.md) (unchanged), [disposition](research/reviews/2026-12-09_pr1_review_disposition.md), [final pre-approval review](research/reviews/2026-12-10_final_preapproval_review.md) and its [disposition](research/reviews/2026-12-10_final_review_disposition.md).

Code is in `e01/` and tests in `tests/`; large local artefacts (environments, checkpoints, caches) are not tracked.
