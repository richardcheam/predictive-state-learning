# Next action

Updated 2026-12-10 (decision log round 14). Update this file with every amendment.

## Current state

- The research foundation (PR #1) is **merged** into `main` (approved foundation `72313a6`, merge `027b670`). The owner has approved the proposal and E01 protocol v0.2.3.
- **M1 is complete** on branch `research/m1-instrument`: 8 gates pass, gate 7 inconclusive, none fail (see [report](experiments/E01/m1/report.md)). A draft PR awaits independent verification.
- Authoritative documents: [proposal](proposal.md) and [E01 protocol v0.2.3](experiments/E01/protocol.md).
- M1 code: `e01/` (package) and `tests/`; artifacts and results report: `research/experiments/E01/m1/`; gate record: [`results.md`](experiments/E01/results.md).

## Authorised

- CPU-only M1 implementation and analysis under protocol v0.2.3, including the bounded fallback of protocol §10.

## Not authorised

- Neural model training, M2, new learning mechanisms, paid compute, manuscript submission or release, and merging the M1 pull request.

## Next action

Independent verification of the M1 draft PR, then an owner decision on: (1) enlarging the relevant support or accepting exploratory status for gate 7, (2) the readout interface, (3) the recorded deviations (decision log round 15). Do not start M2 or merge the PR without owner authorisation.

## Open before M2

The M2 requirements in protocol §8, including full-text review of LRC-JEPA and MEMAUDIT, plus hardware verification (decision log round 9).
