# E01 results

## M1 instrument validation (CPU only, no learned models), amended

Full report with figures: [`m1/report.md`](m1/report.md); raw numbers `m1/results.json`; criteria `m1/gates.json`.

- **Source commit:** `751711dccc6fb7ddea210c7be4a011f06a4b1691` on `research/m1-clean`; tree clean outside the artifact directory: True.
- **Commands:** `python -m e01.run_m1`, then `python -m e01.report`; tests: 55 passed in 204.86s (0:03:24).
- **Dependencies:** `requirements.txt` (full freeze); Python 3.12.7.
- **Hardware / runtime:** Apple M1, 8.0 GB; 1102.8 s wall, peak RSS 209.8 MB; no cache.
- **Randomness:** exact enumeration except seeded development bank (0), replay sample (0), library search (1), split hash string.
- **Status:** instrument validation only; no confirmatory claim.

| Gate | Status | Unmet criteria |
|---|---|---|
| 1 | PASS | all criteria met |
| 2 | PASS | all criteria met |
| 3 | PASS | all criteria met |
| 4 | PASS | all criteria met |
| 5 | PASS | all criteria met |
| 6 | PASS | all criteria met |
| 7 | INCONCLUSIVE | independent evaluation units (layout, za, zb) >= planning figure 619 |
| 8 | PASS | all criteria met |
| 9 | PASS | all criteria met |

Evaluation population: 1280 configurations, 2368 evaluation pairs, 56 independent units (planning figure 619).
