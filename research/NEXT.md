# Next action

Updated 2026-12-10 (decision log Round 28). Historical decisions, round-by-round status and reasoning are in the [decision log](decision_log.md); this file states only the current state.

## Current state

- **E01 is terminated** as a method-development programme (owner decision, Round 26). Final record: [E01 final report](experiments/E01/final_report.md). H1 (protocol v0.2.3 §7) was **not tested**: neither supported nor rejected. The termination rests on insufficient expected scientific novelty and experimental feasibility, not solely on training failure.
- **The broader predictive-state-learning programme remains active.** No successor experiment is defined or authorised.
- Foundation (PR #1) and the M1 instrument (PR #3, merged `d0577f6`) are on `main`. The M2 readiness work, neural feasibility attempts (all failed), design audit, symbolic memory experiment (failed), Round 25 reassessment and the final report are archived in PR #4 ("E01 — Final research report and experimental archive").
- Authoritative documents: [proposal](proposal.md), [charter](charter.md), [E01 protocol v0.2.3](experiments/E01/protocol.md), [M1 report](experiments/E01/m1/report.md), [gate record](experiments/E01/results.md), [final report](experiments/E01/final_report.md), [Round 25 assessment](m2_round25_assessment.md).

## WM01 (pretrained world-model feasibility, Round 28)

Assessment done: [experiments/WM01/feasibility_report.md](experiments/WM01/feasibility_report.md). Verdict: conditionally feasible locally for inference only, high novelty risk. Proposed, awaiting owner decision: WM01-A (no training, about one CPU-hour, pre-registered falsification). Branch `research/round5-world-model-feasibility`; no PR opened.

## Not authorised

- Any WM01 experiment beyond the baseline already run (including probes, adaptation, PokeWorld, training), until the owner decides; any further E01 experiment, theory-note development, witness distillation, neural training or repair, paid compute, held-out evaluation, generator expansion.

## Next step

Owner decision on WM01-A (run it, revise it, or stop) and on the direction of the broader programme. The E01 record is the input to that decision; nothing is queued.
