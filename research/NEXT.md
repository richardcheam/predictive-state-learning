# Next action

Updated 2026-12-10 (decision log round 13). Update this file with every amendment.

## Current state

- Branch `research/foundation`; PR #1 open as a **draft**, not merged. The round 13 amendment applies the final review of commit `b727a1c`.
- Authoritative documents: [proposal](proposal.md) (draft, not approved) and [E01 protocol v0.2.3](experiments/E01/protocol.md) (draft).
- Latest review: [final pre-approval review](reviews/2026-12-10_final_preapproval_review.md) and its [disposition](reviews/2026-12-10_final_review_disposition.md): READY WITH MINOR CORRECTIONS, corrections applied.
- No code, environment, model or result exists. [`results.md`](experiments/E01/results.md) is empty.

## Authorised

- Documentation and review of the research record only.

## Not authorised

- M1 implementation, model training, merging PR #1, publication or submission of any kind, paid compute.

## Next action

1. ChatGPT prepares the consolidated research proposal for the owner's personal assessment.
2. The owner explicitly approves, or requests changes to, the proposal; an approval of M1 implementation is recorded in the decision log.

## If M1 is authorised: first steps

1. Pin Python ≥ 3.11 and minigrid 3.3.0 and record the version lock (protocol §2, §10).
2. Implement and test the Round 6 diagnostic against `experiments/E01/round6_diagnostic_spec.md`: small, exact, and independent of the environment.
3. Build the smallest finite generator with exact inference against brute-force enumeration (gates 1–2), then oracles, measurability checks and information requirements (gates 3–6).
4. Record each gate as pass, fail or inconclusive in `results.md`. If gate 6 fails, apply the bounded fallback in protocol §10 and stop for owner review.

## Open before M2

The M2 requirements in protocol §8, including full-text review of LRC-JEPA and MEMAUDIT, plus hardware verification (decision log round 9).
