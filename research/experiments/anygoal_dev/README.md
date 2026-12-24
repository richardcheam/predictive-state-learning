# AnyGoal development result · 15 December 2026

**Close the simplified hypothesis for these conditions.** Accurate prior knowledge failed the practical utility gate against both alternatives. It sometimes mattered substantially. Neither universal conventional sufficiency nor learned superiority follows. [Approved scope](../../assessments/anygoal_development_scope.md) at 4c15eca, pre-outcome freeze 2b016715daeb118f0fa6305ea981dea0820869de. No tuning or replacement. The 24 evaluation pairs remain sealed.

## Outcomes

A is the common acquisition. B scores are commands to first joint hit or 51 for a 50-command limit (–). Even pairs start with StackT, odd pairs with Antigoal. Each source cell gives episode ID and start index in StackT / Antigoal order. Goals are 25 frames later.

|Pair|Sources|Load x|A|Known|Fresh|Retained|Robust|
|---|---|---:|---:|---:|---:|---:|---:|
|0|360@24 / 198@51|−15|–|2|2|2|2|
|0|same|+15|22|2|2|2|2|
|1|294@16 / 194@4|−15|9|3|3|3|4|
|1|same|+15|8|4|3|4|4|
|2|227@66 / 116@34|−15|–|7|7|8|9|
|2|same|+15|19|49|48|–|8|
|3|349@33 / 362@0|−15|7|9|12|12|11|
|3|same|+15|7|–|11|–|12|
|4|210@40 / 394@12|−15|7|–|–|–|–|
|4|same|+15|7|–|14|–|14|
|5|116@7 / 99@39|−15|17|8|–|8|–|
|5|same|+15|–|10|–|10|–|

|Arm|Actual commands|Hits /12|Both jobs|Block hits|Strict block hits|Mean final xy / yaw °|Contact commands|Plan / elapsed s|
|---|---:|---:|---:|---:|---:|---|---:|---|
|A|253|9|—|9|2|22.79 / 6.73|63|38.84 / 38.90|
|Known|244|9|6|9|0|23.85 / 8.44|67|37.80 / 37.86|
|Fresh|252|9|7|9|0|17.48 / 11.45|72|39.57 / 39.63|
|Retained|249|8|5|9|0|25.57 / 11.27|66|39.28 / 39.33|
|Robust|216|9|7|9|2|19.80 / 11.21|51|32.44 / 32.49|

Charge A once per comparison. Actual A+B command totals are 497, 505, 502 and 469 respectively. No initial joint hits. Joint means pusher and block positions within a combined 20 units and wrapped yaw within 20°. Block hits omit pusher. Strict uses the variants’ one-degree block rule against the supplied +25 target. Pair 2 positive retained reached block tolerance at 21 but never hit jointly. Nominal StackT head alignment and Antigoal's hidden destination are distinct from these intermediate targets. Family completion, release and settling are unmeasured.

### Paired savings

Positive favours left arm. Average signs first, then six pairs. Percentile intervals resample three pairs within each order 10,000 times, seed 42. Net seconds add measured decision-loop elapsed differences to 0.1 s per actual command difference. This serial estimate excludes reset and uses concurrent CPU timings. It is not a real-time throughput guarantee.

|Left vs right|Mean score saved|95% interval|StackT first|Antigoal first|Net s/job|
|---|---:|---|---:|---:|---:|
|Known vs fresh|0.67|−12.50 to 17.83|−6.33|7.67|0.21|
|Known vs robust|−2.33|−15.67 to 14.50|−12.67|8.00|−0.68|
|Known vs retained|0.50|0 to 1|0.50|0.50|0.16|
|Fresh vs robust|−3.00|−9.33 to 0.33|−6.33|0.33|−0.89|
|Retained vs fresh|0.17|−13.25 to 17.58|−6.83|7.17|0.05|
|Retained vs robust|−2.83|−16.67 to 14.08|−13.17|7.50|−0.84|

Known missed five commands, positive lower bounds, consistent order benefit and joint noninferiority. Retained contrasts are descriptive only. Pair 5 alone contributes +42 to the six pair scores against either rival, while 3 and 4 each contribute −18.5. Sample heterogeneity and three pairs per order preclude a population or order effect claim.

### First contact and identification

Fresh reached sustained ≥0.95 correct posterior on the first contact-bearing command in **4/12**, both signs of pairs 2 and 4, below the 10/12 veto. Five reached it later, pair 1 negative became confidently wrong at command 2 and remained wrong at termination, and pair 0 never contacted either load. Four first-contact commands (pairs 1 and 5) produced no measurable block motion at that boundary. The first contact callback can occur at the last physics substep. This possible explanation was not directly timed. A ended confidently correct in ten worlds. Two less certain A posteriors were carried unchanged. Confidence reflects stipulated likelihoods, with no empirical calibration guarantee. The privileged and minimax arms have no inferred confidence.

- Pair 2 positive illustrates the cost of the first push even with immediate identification. Fresh reduced position error by 19.70 while increasing yaw error by 5.46°. Known reduced position error by only 0.42 while reducing yaw error by 1.65°. They hit at 48 and 49 respectively. On the negative load known reduced position error by 14.59 while increasing yaw error by 6.42°. Different first contacts traded translation against rotation.
- Pair 5 positive known moved the block 10.44 on command 3, reducing translation error by 9.75 while adding 4.73° yaw error. Fresh first contacted at 2 without displacement and reached sustained confidence by 8 but timed out. Both known and retained hit at 10. Earlier decisions may matter even after belief catches up.
- Pair 4 positive had equal initial contact progress for known and fresh yet only fresh hit. Approximate search, warm starts, hidden velocities and contact caches can all affect later decisions. Knowing the sign is no optimal-control guarantee. No attribution of causality to calibration or search error.

[All 60 paths](gallery.svg) · [Per-job records](jobs.csv). Red marks pusher position at the end of the first contact command. Coordinates are simulated. CSV block, strict, contact, wrong and sustained are first post-action indices with zero for absent. dx and dyaw are reductions in error, move is translation magnitude and rotation is signed degrees. Empty first-contact fields mean no contact. Confidence columns report probability assigned to the true sign, fixed at 1 for known and 0.5 for robust. Interpret identification flags only in adaptive arms.

## Execution and audit

Local CPU, four concurrent pair workers, 60 jobs, 44 joint hits and 16 limits, no interruptions. 1,214 applied commands, 3,012,638 internal command predictions, reusing chosen first predictions for updates. No extra filter rollouts. Wall 60.87 s, user 184.81 s, system 1.68 s. Engineering within one working day. Zero paid expenditure. No training, checkpoints, cloud or held-out trajectories.

Python 3.11.1, [lock](requirements.txt), [freeze](freeze.sha256). [Extractor](extract.py) used pinned public HDF5 byte ranges, including metadata and selected development rows only. HDF5 internally decompresses chunks of 1,000 states. No reserved window was selected or evaluated. Split commitments are in dev.json. No pixel or action datasets used. Source files outside Git are [base.py](https://github.com/galilai-group/stable-worldmodel/blob/15a5538d492ae524c64cb18cc56a2d70611e877e/stable_worldmodel/envs/pusht/env.py), [stackt.py](https://github.com/galilai-group/AnyGoal/blob/f0cf8c28acfe0ae35b5946dbb637cd6e391d8e0e/anygoal/envs/stackt/env.py) and [pusht_antigoal.py](https://github.com/galilai-group/AnyGoal/blob/f0cf8c28acfe0ae35b5946dbb637cd6e391d8e0e/anygoal/envs/pusht_antigoal/env.py).

[Adapter](physics.py) binds hash-checked upstream body constructors, state setter, step, observations and scoring to headless Pymunk 7.3.0 spaces. It omits randomization wrappers and the goal-rendering physics step. Independent live starts passed zero impulse, zero pusher contact and matched visible reset checks including 0.01 s pusher drift. No sign-specific input enters [planning](planner.py) beyond allowed beliefs. Separate mechanical estimates start with unobserved block velocities zero and no contact caches. Observation rounding to nine decimals removes origin arithmetic noise. Common two-round search, eight elites and warm starts, no worker queries. No real-time controller or upstream video-policy reproduction claimed.

Private LaCie archive under Research/predictive-state-learning/runs/anygoal-dev-20261215. From this directory use the following offline commands. The first requires only NumPy and the committed CSV. The remaining commands verify raw traces, rebuild derived files and check exact equality. No simulator invoked. The original run.py authorization is consumed.

```sh
python audit.py
R=/Volumes/LaCie/Research/predictive-state-learning/runs/anygoal-dev-20261215
(cd "$R" && shasum -a 256 -c SHA256SUMS)
cmp evidence.sha256 "$R/SHA256SUMS"
python audit.py "$R"
python gallery.py "$R"
shasum -a 256 -c results.sha256
```

Independent offline recomputation matched the job table and gallery byte for byte. It checks recorded predictions against innovations and posterior updates, not simulator reproduction. No automatic expansion, evaluation, learned intervention or P3 selection.

## Accepted close-out · 15 December 2026

Independent review of 91f7c33 accepted and Richard closed this simplified hypothesis. Aggregate prior utility failed. Rapid identification fell short of its separate veto. Pair 5 demonstrated meaningful experience-dependent completion benefits on both signs that did not generalize consistently. Known had the sign but lacked block velocities, contact caches and exact search. It was no optimal-control oracle. Preserve the 24 reserved pairs sealed. No rerun, controller optimization, additional parameters or expansion.
