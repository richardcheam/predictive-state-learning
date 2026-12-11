# Predictive State Learning

How can learned representations preserve information from past experience that is needed for future interactions, even when the eventual objective is not known during representation learning?

This is an exploratory research project in predictive representation learning, partial observability and decision-making. No novel architecture or scientific contribution is claimed.

## Status

**Experiment E01 is terminated** as a method-development programme (2026-12-10). It built and validated a controlled instrument, established some exact properties of it, and obtained only negative neural feasibility results; hypothesis H1 was not tested. The broader predictive-state-learning programme remains active; no successor experiment is defined. Start with the [E01 final report](research/experiments/E01/final_report.md). Later pretrained-world-model feasibility work (WM01, a closed negative exploratory experiment and assessments) is archived under [research/experiments/WM01](research/experiments/WM01/feasibility_report.md).

## Research record

- [Next action](research/NEXT.md): current state and what is authorised.
- [E01 final report](research/experiments/E01/final_report.md): established findings, failed feasibility attempts, unresolved questions, lessons, preserved artefacts and limitations.
- [Decision log](research/decision_log.md): cumulative decisions, rounds 1–27.
- [Research charter](research/charter.md) and [proposal](research/proposal.md).
- [Literature register](research/literature_review.md).
- [E01 protocol v0.2.3](research/experiments/E01/protocol.md); [Round 6 diagnostic specification](research/experiments/E01/round6_diagnostic_spec.md); [M1 gate record](research/experiments/E01/results.md) and [M1 report](research/experiments/E01/m1/report.md).
- M2 and later: [readiness assessment](research/m2_readiness.md), [neural design audit](research/m2_neural_design.md), [predictive objective design note](research/m2_predictive_objective_design.md), [Round 25 assessment](research/m2_round25_assessment.md).
- Reviews: [PR #1 review](research/reviews/2026-12-09_pr1_e01_review.md) (unchanged), [disposition](research/reviews/2026-12-09_pr1_review_disposition.md), [final pre-approval review](research/reviews/2026-12-10_final_preapproval_review.md) and its [disposition](research/reviews/2026-12-10_final_review_disposition.md).

Code is in `e01/` and tests in `tests/`; large local artefacts (environments, checkpoints, caches) are not tracked.
