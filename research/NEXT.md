# Next action

Updated 2026-12-10 (decision log round 14). Update this file with every amendment.

## Current state

- The research foundation (PR #1) is **merged** into `main` (approved foundation `72313a6`, merge `027b670`). The owner has approved the proposal and E01 protocol v0.2.3.
- **M1 is in progress** on branch `research/m1-instrument` (draft PR for independent verification once the gate is evaluated).
- Authoritative documents: [proposal](proposal.md) and [E01 protocol v0.2.3](experiments/E01/protocol.md).
- M1 code: `e01/` (package) and `tests/`; artifacts and results report: `research/experiments/E01/m1/`; gate record: [`results.md`](experiments/E01/results.md).

## Authorised

- CPU-only M1 implementation and analysis under protocol v0.2.3, including the bounded fallback of protocol §10.

## Not authorised

- Neural model training, M2, new learning mechanisms, paid compute, manuscript submission or release, and merging the M1 pull request.

## Next action

Complete M1, evaluate all nine gates, and stop for independent review of the evidence. Stop earlier for owner review if the bounded fallback fails, the resource budget is exceeded, or a substantive scope change becomes necessary.

## Open before M2

The M2 requirements in protocol §8, including full-text review of LRC-JEPA and MEMAUDIT, plus hardware verification (decision log round 9).
