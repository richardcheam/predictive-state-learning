# E01 results

## 2026-12-10 — M1 instrument validation (CPU only, no learned models)

Full report with figures: [`m1/report.md`](m1/report.md). Raw numbers: `m1/results.json`; gate record: `m1/gates.json`. All quantities are exact enumerations on a finite support, so no seeds or uncertainty intervals apply except where stated (random bank seed 0, replay sample seed 0, library search seed 1).

- **Code state:** branch `research/m1-instrument` on foundation `72313a6`; the commit SHA is stamped in `report.md`.
- **Commands:** `PYTHONPATH=. .venv/bin/python -m e01.run_m1`, then `-m e01.report`; tests `.venv/bin/python -m pytest -q tests` (18 pass).
- **Dependencies:** `requirements.txt` (Python 3.12.7, minigrid 3.3.0, numpy 2.5.5).
- **Hardware / runtime:** Apple M1, 8 GB; cold run 22.2 s wall, peak RSS 119.3 MB.
- **Status:** development/instrument validation only; no confirmatory claim.

| Gate | Status | Evidence (abridged; see report) |
|---|---|---|
| 1 | PASS | clone replay == reset replay (images, features, carried item, step count, state hash) on 100+100 audited (config, candidate) pairs; mismatches 0+0; source state unchanged… |
| 2 | PASS | factorised posterior == brute-force p(c|h) on all 432 product configurations (16 candidates, one distractor, library cyc01x2+end221x1): posterior-set mismatches 0; V(s), … |
| 3 | PASS | V(s) >= V(h) >= V(o) exact in both families and both utility sets; EVM = 1/6 > 0 (hidden, positive control), EVM = 0 (visible, non-memory control). Deviation: the positiv… |
| 4 | PASS | agent-facing observation is the 7x7x3 egocentric image only (mission, direction, info, coordinates not exposed; asserted); action-only Bayes posterior over z equals the a… |
| 5 | PASS | all protocol §3 attributes (history/observation identifiability, decision dependence, bank informativeness, tie counts, support coverage, evidence age, measurability) and… |
| 6 | PASS | (a) 6 distinct distractor demand levels D_dist > 0 (1.0..9.51 bits) with unchanged decision classes (10) and unchanged sequential bounds; (b) non-empty observation-measur… |
| 7 | INCONCLUSIVE | the generator yields 120 distinct relevant evaluation (config, objective) pairs (72 configurations, 24 factor combinations) against the planning figures 619 (H1 at delta_… |
| 8 | PASS | all 12 exact values of research/experiments/E01/round6_diagnostic_spec.md reproduced (256 and 65,536 encoders, exact rationals); regression tests in tests/test_round6.py… |
| 9 | PASS | CPU only, no neural training; cold-cache wall time on an Apple M1 (8 GB): see resources; peak RSS 119.3 MB; far below the 12 CPU-hour ceiling… |

**Principal findings.** Memory matters only where designed (EVM 1/6 vs exactly 0 in the visible control). The decision needs 3.32 bits (exact sequential memory, 4-bit constructive witness) while prediction needs 5.32 bits plus distractor demand D_dist (1 to 9.5 bits), so capacity brackets exist. Predictive-insufficiency loss is 0 everywhere in this generator. **Limits:** gate 7 inconclusive (120 distinct relevant pairs vs 619 / 3,426 planning figures); D_dist depends on whether the readout sees o_T; the protocol equivalence bound is loose and K = 218 and the in-generator positive control deviate from the provisional protocol (see decision log round 15).
