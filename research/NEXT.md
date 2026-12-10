# Next action

Updated 2026-12-10 (decision log round 17). Update this file with every amendment.

## Current state

- Foundation merged (PR #1; approved foundation `72313a6`, merge `027b670`). Proposal and protocol v0.2.3 approved.
- **M1 complete and independently verified with minor corrections** (PR #3, head `e5056b2`, results source `3f397be`; decision log rounds 16 and 17). Gates: 8 PASS, gate 7 INCONCLUSIVE (56 independent units against 619; statistical claims exploratory by owner decision), none FAIL. PR #3 is **not merged**.
- PR #2 and branch `research/m1-instrument` retired (owner approval, checks in round 17).
- The M2 readiness assessment and the minor documentation corrections are in the follow-up draft PR (branch `research/m2-readiness`, based on `research/m1-clean`): [m2_readiness.md](m2_readiness.md). Verdict: not ready to start M2.
- Authoritative documents: [proposal](proposal.md), [E01 protocol v0.2.3](experiments/E01/protocol.md), [M1 report](experiments/E01/m1/report.md), [gate record](experiments/E01/results.md).

## Authorised

- CPU-only M1 implementation and analysis under protocol v0.2.3, including the bounded fallback of protocol §10.

## Not authorised

- Neural model training, M2, new learning mechanisms, paid compute, manuscript submission or release, and merging the M1 pull request.

## Next action

Owner review of PR #3 (merge decision) and of `m2_readiness.md`. Decisions needed: (1) approve hardening of four weak M1 audit criteria and one product-audit extension (P3; changes the verified head, needs a new cold run and verification); (2) approve the encoder-distinguishability check E0 (small supervised training) and a hardware profiling run; (3) approve the provisional definitions and the bounded development-only pilot (at most 24 CPU-hours, to be re-estimated after profiling), or amend them. Do not start M2, neural training, generator changes or held-out access without separate approval.

## Open before M2

The M2 requirements in protocol §8, including full-text review of LRC-JEPA and MEMAUDIT, plus hardware verification (decision log round 9), and an M2 check that a small encoder separates key colours in the agent cell of the 56x56 RGB frames.
