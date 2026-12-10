# E01 M1 report: instrument validation (protocol v0.2.3, amended)

**Provenance.** Source commit (code that produced these results; the cold run's commit): `f8af68c07e` on `research/m1-clean`, tree clean outside the artifact directory: **True**. Test commit (the commit the test suite ran at, from the ledger): `f8af68c07e`. Artifact commit: the later git commit that adds this directory; it changes no code. Command: `python -m e01.run_m1`. Python 3.12.7, minigrid 3.3.0, numpy 2.5.5; Apple M1, 8.0 GB, macOS-15.1-arm64-arm-64bit. Everything below is exact enumeration on a finite support; nothing involves a learned model. **M1 is evidence about the instrument, not about representation failure.**

## 1. Gate summary

| Gate | Status | Unmet criteria |
|---|---|---|
| 1. Replay | **PASS** | none |
| 2. Exact inference | **PASS** | none |
| 3. Oracle consistency | **PASS** | none |
| 4. Leakage | **PASS** | none |
| 5. Attributes and counts | **PASS** | none |
| 6. Information competition | **PASS** | none |
| 7. Sample adequacy | **INCONCLUSIVE** | independent evaluation units (layout, za, zb) >= planning figure 619 |
| 8. Round 6 diagnostic | **PASS** | none |
| 9. Resources | **PASS** | none |

Every status is computed from the explicit criteria in `gates.json` (all criteria, met or not, are listed there).

## 2. What changed after the first M1 review

The first M1 pass used one layout (144 configurations). The amendment (i) pools four hidden layouts and a fifth exploration script, (ii) adds a fourth key colour, giving **1280 relevant configurations** instead of 144, (iii) reports coverage across the whole bank, (iv) replaces the decision-oriented bound in B_free by a verified predictive machine, (v) validates the 56x56 RGB pipeline, and (vi) removes the support cache and records provenance from a clean tree. See the decision log (round 16) for the full list and the deviations.

### Audit hardening (round 17)

Four audit weaknesses found by the independent review were corrected without touching the generator, bank or population: (1) gate 1 now audits the production `run_candidate` path with a full source-state fingerprint (hash, step count, carried item, pose, grid encoding, RNG state); (2) gate 4 enforces the agent interface (one audited observation function, alphabet, mission/step invariance, hidden-factor independence, 180-degree rotation invariance); (3) gate 6 recomputes every integer capacity level from per-time state counts and requires the constructed predictive product machine to be exact on brute-force products; (4) gate 9 uses a measured ledger (wall and CPU separately, tests and development included). The brute-force product audit now covers three layout/m cases. `tests/test_hardened_gates.py` shows that each hardened gate fails on a deliberately introduced violation. Round 18 closed the five remaining review findings: gate 1 also compares the outcome-change flags `chg`; gate 4 also varies the tile-colour factors, uses several step shifts and rotation worlds; gate 9 records the test process's own exit status (no shell pipeline) and requires the test commit to equal the source commit; provenance distinguishes source, test and artifact commits; product-audit claims are narrowed to what was brute-forced (table in section 12).

## 3. The instrument

![environment](figures/environment.png)

- **World.** 7x7 MiniGrid rooms. Hidden factors z = (za, zb, zq, zt): colours of the keys in two niches (4 colours each) and of two floor tiles (2 each): 64 combinations.
- **Layouts.** A (spur 2, arms 2+2, the original), B (spur 1), C (left arm 1), D (right arm 1) change the distances, hence which candidates fetch which key, evidence ages and local views.
- **Exploration scripts** (observation-independent, part of the configuration): `ab`, `ba`, `a`, `b`, `none`. Idle padding is the no-op toggle, also used by short candidates, and each key trip includes one idle step while carrying (decision log round 16).
- **Candidates.** The accepted structured bank, K = 218, H = 10, unchanged. Outcome features: carried key colour (4) and end_on_red_tile; 6 measurable and 2 tile utilities.
- **Distractors.** m independent deterministic streams drawn as an overlay on far-row cells that are asserted never visible, so they cannot occlude or change dynamics.
- **Non-memory control.** Layout V keeps the keys in the query row so that o_T identifies the decision.

### Bank reach in each layout

| Layout | configurations | informative fraction | candidates that pick up some key |
|---|---|---|---|
| A | 320 | 0.57 | 2 |
| B | 320 | 0.57 | 4 |
| C | 320 | 0.57 | 3 |
| D | 320 | 0.57 | 3 |

The bank was designed around layout A; the table shows that it still reaches keys in B, C and D. Informativeness differs, so layouts are not interchangeable.

## 4. Memory matters exactly where it should

![oracle values](figures/oracle_values.png)

| Family (measurable utilities) | V(o_T) | V(h_T) | V(s_T) | EVM | unavailable loss | predictive-insufficiency loss |
|---|---|---|---|---|---|---|
| hidden (4 layouts pooled) | 3/8 | 8/15 | 55/96 | 19/120 | 19/480 | 0 |
| visible (control) | 55/96 | 55/96 | 55/96 | 0 | 0 | 0 |

In the hidden family no instance is identifiable from the current observation (0 of 7680); 6144 are identifiable from the history. The `none` script leaves both keys unknown, which is the unavailable loss.

## 5. Observation measurability and predictive insufficiency

![measurability](figures/measurability.png)

- Carried-key features are strictly observation-measurable for every candidate; the tile feature for 46% (hidden) and 64% (visible).
- The weaker joint-distribution condition holds for all tested feature sets (violations [0, 0, 0]), so the **predictive-insufficiency loss is 0** in every family. A constructed unit test shows the diagnostic does detect a loss when one exists.
- Blind-bank diagnostic (146 candidates never revealing tile q): the weak condition fails (`weak_ok` = False), yet the value loss is still 1/160. A violated condition need not cost value.

## 6. Information requirements and capacity witnesses

![requirements](figures/information_requirements.png)

| Quantity (hidden family, state-only readout) | Value |
|---|---|
| Lossless storage H(z) | 6.00 bits |
| Terminal decision classes R_term0 | 63 classes = 5.98 bits |
| Terminal predictive classes R_pred0 (no distractors) | 270 classes = 8.08 bits |
| Decision memory, lower bound / constructive upper bound | 5.98 / 5.98 bits (63 / 63 states; exact = True) |
| Decision witness (time-indexed machine) | 6 bits, deterministic True, exact on all 1280 configurations True |
| Protocol equivalence bound for decisions, max_t U_t | 651 states = 9.35 bits (loose; **decisions only**) |
| Predictive memory, lower / constructive upper bound | 8.08 / 8.08 bits (270 / 270 states) |
| Predictive machine | 9 bits, deterministic True, exact True |

![sequential bounds](figures/sequential_bounds.png)

**Correction to B_free.** The first pass set B_free from the decision equivalence bound. That bound merges prefixes that share decisions, so it says nothing about prediction. B_free now comes from a constructive *predictive* machine whose terminal label is the history-level predictive class, combined with a verified machine for each distractor stream (product of per-time class counts, valid by independence of the streams from the relevant world and from each other; verified by brute force only in the three small product audits below, not for the 9-class library of the capacity table). These are statements about theoretical state machines, not about what a trained recurrent or JEPA model will learn.

| m | library | D_dist (bits) | R_pred0 | predictive machine, upper bound (bits) | witness bits | B_bind | B_free |
|---|---|---|---|---|---|---|---|
| 1 | `cyc222x3+cyc1x1+cyc2x1` | 1.00 | 9.08 | 9.08 | 6 | 6..9 | 10 |
| 2 | `cyc222x3+cyc1x1+cyc2x1` | 2.00 | 10.08 | 10.08 | 6 | 6..10 | 11 |
| 3 | `cyc222x3+cyc1x1+cyc2x1` | 3.00 | 11.08 | 11.08 | 6 | 6..11 | 12 |
| 1 | `end11010200101002221200x2+` | 1.00 | 9.08 | 9.08 | 6 | 6..9 | 10 |
| 2 | `end11010200101002221200x2+` | 2.00 | 10.08 | 10.08 | 6 | 6..10 | 11 |
| 3 | `end11010200101002221200x2+` | 3.00 | 11.08 | 11.08 | 6 | 6..11 | 12 |
| 1 | `cyc221x3+cyc121x3+cyc110x3` | 3.17 | 11.25 | 11.25 | 6 | 6..11 | 12 |
| 2 | `cyc221x3+cyc121x3+cyc110x3` | 6.34 | 14.42 | 14.42 | 6 | 6..14 | 15 |
| 3 | `cyc221x3+cyc121x3+cyc110x3` | 9.51 | 17.59 | 17.59 | 6 | 6..17 | 18 |

The state-only readout is primary. With a readout that also sees o_T, D_dist is smaller (0 for the simple libraries); those numbers are kept in `results.json` under `secondary_oT_readout`. Predictability (mean conditional entropy) equals H(S_0..S_T)/(T+1) for deterministic streams, so it is independent of predictive demand: 6 demand levels have libraries with different predictability.

![predictability vs demand](figures/distractor_predictability_vs_demand.png)

## 7. Coverage

![coverage](figures/coverage.png)

Counting unit: one occurrence = one exploration step of one configuration. The diagnostics are the protocol's three: local (observation, action) coverage, outcome-changing transitions, and the preliminary length-3 action n-gram proxy.

- Across the **whole bank** only 1% of (configuration, candidate) pairs are fully covered by the local key (mean step coverage 61%); outcome-changing transitions are covered for 100% of pairs; the 3-gram proxy holds for 0% of candidates. Results are insensitive to n_min in {1, 5, 20} (see `results.json`) because contexts are either absent or replicated many times.
- Evaluation-set membership (pairs): base 2368; + chosen candidate locally covered 2368; + outcome transitions and an optimal candidate covered (**primary rule**) 2368; + 3-gram proxy 0. The 3-gram proxy removes every instance, so it is reported as a sensitivity label, not used as a filter; candidates failing it are the large majority and are analysed separately.
- **Caveat.** The local and outcome-transition filters remove no instance here because of two generator choices made for this amendment (toggle padding shared by exploration and candidates, and an idle step while carrying). Before them, only layout A instances with unpadded candidates were in support (120 pairs in the first pass). The filters are therefore informative about the bank (most pairs uncovered), not selective on the evaluation set.
- Coverage of the oracle's chosen candidate says little about the rest of the bank: most candidates are out of support for most configurations, which is why predictions about counterfactual candidates will extrapolate.

## 8. Evaluation diversity (gate 7)

![diversity](figures/evaluation_diversity.png)

Declared before the analysis: for the measurable (carry) objectives the **independence unit is (layout, za, zb)**; scripts and tile factors replicate the same decision problem, objectives are correlated repeated measures, and distractor replicas are never counted. Splits assign whole units by a seeded hash; a leave-one-layout-out split holds out whole layouts.

| Count | Value |
|---|---|
| (configuration, objective) pairs in the evaluation set | 2368 |
| distinct configurations | 896 |
| independent units (layout, za, zb) | 56 of 64 |
| distinct decision problems (unit, objective) | 148 |
| effective units (inverse Simpson) | 47.2 |
| pairs per split | {'train': 1632, 'test': 464, 'val': 272} |
| units per split | {'train': 37, 'test': 11, 'val': 8} |
| pairs by layout | {'A': 304, 'B': 880, 'C': 880, 'D': 304} |

**Exact finite-population evaluation** is complete: every configuration of the declared population is enumerated, so values and oracle comparisons on it are exact and carry no sampling error. **Statistical generalisation** beyond this population is a separate claim and is limited: 56 independent units against the planning figure of 619 (full H1 rule at delta_plan = 0.10) and 3426 (equivalence). The enlargement was bounded and the targets were not forced; gate 7 is therefore INCONCLUSIVE.

## 9. RGB distinguishability (56x56, 8 px tiles)

- Our decode-and-render path equals MiniGrid's own `RGBImgPartialObsWrapper` frame on 5480 of 5480 sampled states without overlay.
- 3721 distinct sampled symbolic images (exploration, candidate replays, distractor overlays, all layouts) give 3721 distinct RGB images: **0 collisions**.
- Tile level: any two distinct visible cell encodings differ in at least 16 of 64 pixels; in the agent cell (triangle drawn over the carried key) at least 8 of 64. Pixel distinctness is necessary, not sufficient, for learnability: M2 must still verify that a small encoder separates key colours in the agent cell.

## 10. Round 6

![round 6](figures/round6.png)

The exact enumeration reproduces every value of the specification. This is a constructed finite-state problem, not evidence about neural representations; uniform weighting remains a mandatory baseline.

## 11. Negative, inconclusive and limiting results

- **Gate 7 INCONCLUSIVE.** 56 independent units against 619; the finite population is exact but small and replicated.
- **Coverage is thin for counterfactual candidates**; the n-gram proxy removes everything. Out-of-support candidates are labelled, not discarded.
- **Predictive insufficiency is absent in this generator** (loss 0); a learned gap would come from approximation or optimisation.
- **Theoretical capacity is not learned capacity.** B_bind and B_free describe time-indexed state machines on a finite support.
- **Protocol decision-equivalence bound is loose** and is not a predictive bound.
- **Distractor demand depends on the readout interface**; state-only is primary (owner decision).
- **Single toy family.** Deterministic dynamics, binary utilities, one candidate grammar. No claim about learned models.

## 12. Resources and reproducibility

Cold run (no cache exists): 1165.1 s wall and 1140.7 s CPU (user + system of this process), peak RSS 220.5 MB, on Apple M1 (8.0 GB). Phase times (cumulative s): {'round6': 2.1, 'supports': 1031.7, 'families': 1059.0, 'diagnostics': 1061.6, 'audits': 1163.1, 'distractors': 1164.2, 'figures': 1165.1}.

Measured resource ledger (`ledger.jsonl`; wall and CPU time separately, whole child process tree):

| category | commands | wall s | CPU s | failed |
|---|---|---|---|---|
| production | 1 | 1166 | 1141 | 0 |
| verification | 1 | 209 | 209 | 0 |

Development before the ledger existed was timed by wall clock only; the documented estimate (`prior_resource_estimates.json`, upper bound 6982 CPU s, an estimate not a measurement) is added. Total including the estimate: 2.31 CPU-hours against the 12 CPU-hour ceiling.

Product-audit budgets (bounded; CPU seconds, peak memory):

| layout | m | relevant configs | product configs | candidates | CPU s | peak RSS MB |
|---|---|---|---|---|---|---|
| A | 1 | 320 | 960 | 16 | 33.9 | 220.5 |
| B | 2 | 180 | 720 | 18 | 28.7 | 220.5 |
| C | 3 | 80 | 640 | 17 | 21.7 | 220.5 |

Product-audit scope (what was actually brute-forced; no claim beyond it): the factorisation and the constructed product machine are verified only for these libraries, layouts and sizes. In cases B and C the distractor factor is 1 before the last one or two time steps, so the product structure over time is exercised only at the end; all m streams in a case share one library; o_T multiplication is exercised only where the o_T distractor factor exceeds 1.

| layout | m | library | brute-force terminal classes | distractor class counts over t (distinct values) | first t with distractor factor > 1 | product configs |
|---|---|---|---|---|---|---|
| A | 1 | cyc01x2+end221x1 | 204 | [1, 2, 3] | 1 of 30 | 960 |
| B | 2 | cyc01x1+end21x1 | 152 | [1, 2] | 28 of 29 | 720 |
| C | 3 | cyc01x1+end21x1 | 160 | [1, 2] | 28 of 28 | 640 |

Tests: 61 passed in 208.44s (0:03:28). Earlier first-pass timings (223 s, 146 s, 22.2 s) are superseded: the 22.2 s run was fully warm and the 146 s run only partly cold.

```
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt   # full pinned freeze
.venv/bin/python -m e01.account --ledger research/experiments/E01/m1/ledger.jsonl --label tests --category verification --output research/experiments/E01/m1/pytest.txt -- .venv/bin/python -m pytest -q tests   # records the test process's own exit status (no pipeline)
PYTHONPATH=. .venv/bin/python -m e01.run_m1
PYTHONPATH=. .venv/bin/python -m e01.report
```

**Known limits of the audits (reported by the independent reviews; none is a demonstrated leak in the production observation, which is `env.image()`).** Gate 4 probes the hidden key colours only at the end of the `none` script and the tile colours only outside floor-tile cells, step-count probes cover shifts up to 17 and never run the candidate phase, so a leak that appears only after a pickup, inside floor-cell colour channels, or after about 48 steps would not be detected. Gate 1's fingerprint holds attribute names, not the values of grid or carried-object attributes, and the reset replay shares `explore`, `step`, `features`, `local_key` and `agent_observation` with production, so a common-mode bug in those would pass; it samples 100 candidates per layout. The ledger is self-attested JSON (hand editing is not detected) and gate 9 does not check that the verification command is the full test suite. The product audits cover three small cases (section 12).

Seeds: random development bank 0, replay sample 0, library search 1, split hash seed string `e01-m1-split-v1`; every other computation is exact and deterministic. Configuration echoed in `results.json`.
