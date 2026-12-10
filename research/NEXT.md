# Next action

Updated 2026-12-10 (decision log round 14). Update this file with every amendment.

## Current state

- The research foundation (PR #1) is **merged** (approved foundation `72313a6`, merge `027b670`). The owner approved the proposal and protocol v0.2.3.
- **M1 is complete including the completion amendment** (decision log round 16), on branch `research/m1-clean` (draft PR, supersedes PR #2, which tracked `.venv/` files and was left untouched). Gates: 8 PASS, gate 7 INCONCLUSIVE (56 independent units against 619), none FAIL. Report: [m1/report.md](experiments/E01/m1/report.md).
- Authoritative documents: [proposal](proposal.md) and [E01 protocol v0.2.3](experiments/E01/protocol.md).
- Code: `e01/`, `tests/`; pinned `requirements.txt`; gate record [`results.md`](experiments/E01/results.md).

## Authorised

- CPU-only M1 implementation and analysis under protocol v0.2.3, including the bounded fallback of protocol §10.

## Not authorised

- Neural model training, M2, new learning mechanisms, paid compute, manuscript submission or release, and merging the M1 pull request.

## Next action

Independent verification of the new draft PR. Then owner decisions: (1) close PR #2 and branch `research/m1-instrument` (history contains `.venv/`); (2) gate 7: accept exploratory status for statistical claims or authorise a larger generator (more niches or colours would raise independent units; 619 needs roughly 10x); (3) the recorded design choices (toggle padding, idle-while-carrying). Do not start M2 or merge without owner authorisation.

## Open before M2

The M2 requirements in protocol §8, including full-text review of LRC-JEPA and MEMAUDIT, plus hardware verification (decision log round 9), and an M2 check that a small encoder separates key colours in the agent cell of the 56x56 RGB frames.
