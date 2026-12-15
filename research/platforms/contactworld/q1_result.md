# Q1 · exact replay passed, insufficient decision headroom

15 December 2026 · [Protocol 99f7811](qualification.md) · [Both attempts and recovery](q1_execution.md) · PR #18

**Stop at the frozen headroom gate.** Four post-selected starts, sixteen unique six-command endpoints. All 24 unordered comparisons were near-ties for the primary test. Maximum within-start D differences were 0.02474, 0.05185, 0.01618 and 0.04095 in lane order. Each falls below 0.20 and no pose hit changed. Zero informative starts (three required). Best fixed A mean D 1.07931 versus per-start oracle 1.06646 gives 0.01284 headroom (0.10 required). Even a perfect selector on this menu could not meet the required gain.

P–D, O–D and P–O consequential agreement are **undefined** for every start and overall. For each start zero eligible corrections, reversals or ties out of zero. The ranking gate cannot qualify. Do not assign zero accuracy or diagnose predictor versus encoder failure. [The reached-embedding control](qualification_sources.md#15-december--pre-decision-update) requires meaningful outcome separation to support that interpretation.

P and O both choose D on 68 (physically last), disagree on 118 (C versus D) and 137 (B versus A), and both choose A on 7. Mean P regret beats strongest conventional recent response by 0.00531 with just one strict improvement on 7 and no extra hit. Hybrid improvement is 0.00266 against 0.05 required. Nominal and recent kinematics use privileged poses, ICP uses observed clouds. The archived prior samples represent ordinary support. Mean per-channel standard deviations across rows for first command / whole sequence were 0.0895/0.0985, 0.0912/0.0920, 0.0963/0.0964 and 0.0778/0.0879. Distinct actions did not imply consequential outcomes here.

**Guard caveat.** P mean D 1.07352 beats feedback 1.22436 by 0.15084 with equal pose hits and one versus zero combined hits. Every fixed slot also beats this guard by over 0.10. On 7 alone guard D was 0.89350 versus P 0.29896. Recomputed guard commands and verified target signs against logged targets (maximum residual 2.46e−8 m and 5.45e−8 rad). Measured translation projected positively on commands on only 16/24 transitions, rotation 24/24. The numerical guard test passes but tracking is imperfect. No credit for predictive selection from this contrast.

All A–D trajectories at each of 28, 29 and 30 had neither predicate on 68/118, pose only on 137 and both on 7. Guard had pose only on 137 and 7. Thus 7 shows a different suffix can meet both predicates over these three boundaries. The archived native feedback suffix on 7 missed insertion at 28 and on 137 passed insertion only at 30. S2 remains failed. On 137 the native final insertion contrasts with all four menu failures. Feedback differs in replanning and actions, outside the paired menu. Even on 7 the lowest D (A) has a larger keypoint gap than D. Right tactile field norms across boundaries 24–30 ranged 0.0117–0.0296 and relative origin drift stayed below 1.36 mm. Neither establishes grasp quality or real penetration.

**Recommendation.** Close this screen. The limiting evidence is lack of consequential choice within typical first-round proposals on these late prefixes. Prioritize evidence of physically distinct feasible decisions before attributing errors to a representation or pursuing an intervention. No expanded menu, retrospective thresholds, new qualification or P3 selection. Preserve the reusable exact replay and three-way scoring path. The sample cannot settle general predictive or tactile value.

## Six-command endpoint rankings

Each cell gives raw cost (rank, 1 best). D uses the worst of four normalized pose errors. Hit means D < 1. Insertion uses the native mean keypoint gap below 7.9916 mm. Each row represents one unique menu endpoint. P was sealed before execution, O uses actual endpoint observations, D uses simulator poses. No primary ties.

| Start | Slot · source row | P | O | D | Hit | Insertion |
|---|---|---|---|---|---|---|
| 68 | A · 15 | 174.93570 (4) | 185.92834 (3) | 1.95488 (2) | 0 | 0 |
| 68 | B · 70 | 165.52640 (2) | 191.43637 (4) | 1.94167 (1) | 0 | 0 |
| 68 | C · 72 | 173.25406 (3) | 184.19452 (2) | 1.95847 (3) | 0 | 0 |
| 68 | D · 83 | 164.56613 (1) | 164.21741 (1) | 1.96640 (4) | 0 | 0 |
| 118 | A · 7 | 22.38417 (4) | 15.54855 (2) | 1.20073 (3) | 0 | 0 |
| 118 | B · 30 | 22.34055 (3) | 21.64174 (4) | 1.21441 (4) | 0 | 0 |
| 118 | C · 95 | 20.95923 (1) | 20.36473 (3) | 1.16256 (1) | 0 | 0 |
| 118 | D · 98 | 21.35130 (2) | 14.87422 (1) | 1.18675 (2) | 0 | 0 |
| 137 | A · 51 | 30.12083 (2) | 60.51524 (1) | 0.86266 (1) | 1 | 0 |
| 137 | B · 54 | 27.03221 (1) | 78.42520 (4) | 0.86615 (2) | 1 | 0 |
| 137 | C · 57 | 33.08295 (4) | 64.66049 (2) | 0.87701 (3) | 1 | 0 |
| 137 | D · 91 | 32.48725 (3) | 75.81045 (3) | 0.87884 (4) | 1 | 0 |
| 7 | A · 41 | 57.77081 (1) | 29.20313 (1) | 0.29896 (1) | 1 | 1 |
| 7 | B · 54 | 63.39081 (3) | 36.47237 (2) | 0.33992 (4) | 1 | 1 |
| 7 | C · 76 | 59.59597 (2) | 49.26792 (4) | 0.32022 (3) | 1 | 1 |
| 7 | D · 87 | 67.55418 (4) | 39.56974 (3) | 0.31255 (2) | 1 | 1 |

## Utility

Mean over all four starts. Regret is excess D over the best available menu row. Tied choices receive mean utility. Persistence ties all rows, with A first on deployment. Hybrid chooses C on 118 and ties A/C on 7 (A first). Every fixed-menu selector has two pose hits and one simultaneous hit. O uses hindsight.

| Rule | Mean D | Mean regret | Regret 68 | 118 | 137 | 7 |
|---|---|---|---|---|---|---|
| P | 1.07352 | 0.00705 | 0.02474 | 0.00000 | 0.00348 | 0.00000 |
| energy | 1.08971 | 0.02325 | 0.01321 | 0.05185 | 0.01434 | 0.01359 |
| hybrid | 1.07618 | 0.00971 | 0.02474 | 0.00000 | 0.00348 | 0.01063 |
| icp | 1.08971 | 0.02325 | 0.01321 | 0.05185 | 0.01434 | 0.01359 |
| nominal | 1.08971 | 0.02325 | 0.01321 | 0.05185 | 0.01434 | 0.01359 |
| persistence | 1.08389 | 0.01742 | 0.01369 | 0.02855 | 0.00850 | 0.01895 |
| recent | 1.07883 | 0.01237 | 0.02474 | 0.00000 | 0.00348 | 0.02125 |
| stock | 1.07352 | 0.00705 | 0.02474 | 0.00000 | 0.00348 | 0.00000 |
| O | 1.07869 | 0.01223 | 0.02474 | 0.02418 | 0.00000 | 0.00000 |
| fixed A | 1.07931 | 0.01284 | 0.01321 | 0.03817 | 0.00000 | 0.00000 |
| fixed B | 1.09054 | 0.02407 | 0.00000 | 0.05185 | 0.00348 | 0.04095 |
| fixed C | 1.07956 | 0.01310 | 0.01680 | 0.00000 | 0.01434 | 0.02125 |
| fixed D | 1.08614 | 0.01967 | 0.02474 | 0.02418 | 0.01618 | 0.01359 |

## Physical audit

Lengths in mm and angles in degrees. Peg and hand show position / orientation errors. Socket-axis origin separation h equals world vertical separation at recorded precision here. Advance = anchor h minus final h, never absolute penetration. Drift is maximum peg-origin change in the hand frame relative to the anchor. FF is the archived S2 feedback suffix, outside Q1 rankings. G is the privileged guard.

| Start | Slot | Peg | Hand | h | Advance | Lateral | Tilt | Keypoint gap | Drift |
|---|---|---|---|---|---|---|---|---|---|
| 68 | A | 17.974 / 11.201 | 19.549 / 12.207 | 18.038 | -0.129 | 1.349 | 11.545 | 38.963 | 0.655 |
| 68 | B | 17.891 / 10.068 | 19.417 / 10.008 | 17.972 | -0.063 | 0.975 | 10.276 | 35.761 | 0.676 |
| 68 | C | 17.957 / 11.118 | 19.585 / 11.169 | 18.021 | -0.112 | 1.351 | 11.308 | 38.358 | 0.382 |
| 68 | D | 18.069 / 10.096 | 19.664 / 9.766 | 18.142 | -0.233 | 1.312 | 10.914 | 37.439 | 0.379 |
| 68 | G | 18.027 / 9.072 | 19.851 / 5.813 | 18.106 | -0.197 | 1.387 | 10.425 | 36.203 | 1.352 |
| 68 | FF | 17.935 / 10.684 | 19.653 / 9.724 | 18.002 | -0.093 | 1.449 | 11.780 | 39.539 | — |
| 118 | A | 11.596 / 3.158 | 12.007 / 3.841 | 11.861 | 0.508 | 0.710 | 4.385 | 17.986 | 0.685 |
| 118 | B | 11.669 / 3.484 | 12.144 / 3.949 | 11.934 | 0.435 | 0.778 | 4.751 | 18.849 | 0.406 |
| 118 | C | 11.236 / 3.309 | 11.626 / 6.091 | 11.500 | 0.869 | 0.782 | 4.552 | 18.106 | 0.483 |
| 118 | D | 11.500 / 3.655 | 11.867 / 5.636 | 11.764 | 0.605 | 0.636 | 5.179 | 19.713 | 0.636 |
| 118 | G | 11.631 / 2.575 | 11.895 / 3.135 | 11.895 | 0.474 | 0.626 | 3.958 | 17.091 | 1.343 |
| 118 | FF | 11.722 / 3.575 | 12.072 / 4.914 | 11.986 | 0.383 | 0.913 | 4.923 | 19.274 | — |
| 137 | A | 8.258 / 4.464 | 8.627 / 6.398 | 8.431 | 0.182 | 0.446 | 2.781 | 12.065 | 0.8 |
| 137 | B | 8.228 / 3.596 | 8.661 / 7.948 | 8.405 | 0.207 | 0.381 | 2.298 | 11.066 | 0.8 |
| 137 | C | 8.211 / 3.798 | 8.770 / 5.008 | 8.383 | 0.229 | 0.453 | 2.856 | 12.188 | 0.407 |
| 137 | D | 8.359 / 3.744 | 8.788 / 6.835 | 8.533 | 0.079 | 0.436 | 2.690 | 11.951 | 0.599 |
| 137 | G | 7.948 / 2.322 | 8.293 / 2.140 | 8.141 | 0.471 | 0.106 | 0.736 | 8.482 | 0.497 |
| 137 | FF | 7.323 / 2.228 | 8.823 / 8.084 | 7.518 | 1.094 | 0.011 | 0.447 | 7.656 | — |
| 7 | A | 0.677 / 4.484 | 2.259 / 4.265 | 0.354 | 7.771 | 0.778 | 2.490 | 7.265 | 0.645 |
| 7 | B | 1.612 / 4.868 | 3.399 / 4.597 | 1.513 | 6.611 | 0.822 | 2.218 | 6.706 | 0.174 |
| 7 | C | 0.788 / 4.803 | 2.488 / 4.112 | 0.108 | 8.017 | 0.724 | 1.898 | 5.545 | 0.369 |
| 7 | D | 0.702 / 4.688 | 2.172 / 4.548 | 0.176 | 7.948 | 0.737 | 1.861 | 5.439 | 0.738 |
| 7 | G | 7.177 / 1.357 | 8.935 / 1.237 | 7.363 | 0.762 | 0.354 | 1.790 | 9.275 | 0.64 |
| 7 | FF | 3.308 / 0.980 | 5.403 / 2.966 | 3.444 | 4.681 | 0.379 | 0.431 | 3.730 | — |

## Execution and provenance

The first interruption remains separate in private/q1. Replacement private/q1r2 on LaCie contains 28 lane videos, 217 four-lane boundaries, raw control and sensor arrays, 168 prefix query records, seven endpoint batches, logs, manifests and receipts. Both A and B duplicates agreed exactly across all 31 boundaries and endpoint embeddings and scores. All seven prefixes matched S2 on all archived fields. Operational fidelity does not establish complete PhysX hidden-state identity. A/AA release followed independent generation and SHA-256 readback. All nine bundles verified (117,767,420 bytes). Supervisor exit 0. Read q1_result.py with ../selected/rows.npz then q1_evidence.py from the recovered directory for result.json and evidence.json. The latter joins the raw sensor, goal, action and embedding hashes to all arms. The guard has no predicted score.

- Bank SHA-256 378e9748fab17f30cb933668b60d927cdf16b357832a083f5ce61ff37d8057e2.
- result.json edabc343bbf604db5c220a2417a998e6a8cd039e885ea40f13da7aadb5a04bca.
- evidence.json 93d32cf667385d12d2ec2ecb1bb850ffb09b7e3b1cd8500ec95244be6bb4355f.
- verified.json 97cf0ea6b5192a3739d34582fdd32b42ba211e9ff06ebce6c5d23b14909bd552.

Replacement started 11:52:50.213 UTC and deletion completed 12:10:50.483 UTC (18m 0.270s). In-process timers A/AA/B/BB/C/D/guard were 52.19/52.04/52.23/52.11/52.21/51.99/51.96 s, excluding container preparation and transfer. 7 × 4 × (1 settle + 24 prefix + 6 suffix) = 868 commands. Across attempts 16 rejected requests, two sequential allocations, 26m 17.731s through deletion, 872 commands, seven additional endpoint batches. VM and disk inventories empty. Existing Iowa subnet retained. All 22 replacement objects including operator release verified and live copies cleared. Registry unchanged.

Estimated replacement reserve $0.48 gross at zero offset (19 minutes at [Iowa $0.853624312/h](https://cloud.google.com/products/compute/pricing/accelerator-optimized), $0.01 disk, same-region image and inputs, $0.025 recovery and transfer, $0.05 storage/logs/operations, ×1.35 tax/FX). With $0.39 prior reserve, cumulative $0.87 against $2.25 pending actual billing. No remaining authorization to execute.

Cross-check using logged scalar errors instead of pose recomputation differed by at most 0.000029 D across 16 endpoints. All hit labels and primary orderings agreed. The protocol uses recomputed poses.
