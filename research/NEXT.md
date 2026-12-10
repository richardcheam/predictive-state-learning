# Next action

Updated 2026-12-10 (decision log round 17, continued). Update this file with every amendment.

## Current state

- Foundation merged (PR #1; approved foundation `72313a6`, merge `027b670`). Proposal and protocol v0.2.3 approved.
- **M1 complete and independently verified with minor corrections** (PR #3, head `e5056b2`, results source `3f397be`; decision log rounds 16 and 17). Gates: 8 PASS, gate 7 INCONCLUSIVE (56 independent units against 619; statistical claims exploratory by owner decision), none FAIL. PR #3 is **not merged**.
- PR #2 and branch `research/m1-instrument` retired (owner approval, checks in round 17).
- The M2 readiness assessment and the minor documentation corrections are in the follow-up draft PR (branch `research/m2-readiness`, based on `research/m1-clean`): [m2_readiness.md](m2_readiness.md). Verdict: not ready to start M2.
- Authoritative documents: [proposal](proposal.md), [E01 protocol v0.2.3](experiments/E01/protocol.md), [M1 report](experiments/E01/m1/report.md), [gate record](experiments/E01/results.md).

## Round 17b status

- M1 hardening done on `research/m1-clean`: code `751711d`, stale-test fix `c56954d`, artifacts `4eeee69` (cold run from clean `751711d`, 1,103 s; tests 55 passed at `c56954d`; scientific values identical to the verified `e5056b2` results). Tag `m1-verified-e5056b2` keeps the previously verified head. Independent verification of the amended head: **verified with minor corrections** (decision log round 17 continued; six residual audit gaps listed, not fixed; production commit `751711d`, tests at `c56954d`).
- E0 done (development units only): learnable, but off-target invariance missing and cell-swap fails; see `m2_readiness.md` section 8. Held-out manifest sealed at `bf2ce87`. Expenditure 3,874 s wall, 8,345 CPU-seconds (2.32 CPU-hours).
- `m2_readiness.md` corrected (power MDE 0.33 for 56 units, 0.75 for about 11 held-out units; staged plan).

## Authorised

- CPU-only M1 implementation and analysis under protocol v0.2.3; M1 audit hardening; the E0 encoder check and hardware profile (limited supervised training, development units only, local hardware) - all completed.

## Not authorised

- Neural model training, M2, new learning mechanisms, paid compute, manuscript submission or release, and merging the M1 pull request.

## Next action

Owner decisions: (1) review the amended-head verification (residual gaps 1 to 5 in the decision log; decide whether to fix them with another cold run before merging PR #3); (2) whether to authorise the E0 repair (off-target and re-render checks, about 35 CPU-minutes) and Stage 1 neural feasibility (cap 3 CPU-hours); (3) review of `m2_readiness.md`.

## Open before M2

The M2 requirements in protocol §8, including full-text review of LRC-JEPA and MEMAUDIT, plus hardware verification (decision log round 9), and completion of the E0 dependence checks (the encoder separates all four target types; see readiness section 8).
