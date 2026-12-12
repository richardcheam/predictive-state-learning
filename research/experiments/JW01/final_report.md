# JW01 — final report: JEPA-WM Push-T planning reference (Rounds 43 to 46)

JW01 is closed as a **validated planning reference**. Its artifacts (frozen manifest, drivers, per-episode results, controls, hashes) are kept for reuse; nothing is deprecated.

## 1. Established planning capability
- The released JEPA-WM Push-T checkpoint (arXiv 2512.24497, upstream `facebookresearch/jepa-wms` commit `13cf1d9c`), with its original CEM planner (30 iterations, 300 samples, 10 elites, horizon 6, frameskip 5, context 2, alpha 0.1), plans successfully from pixels in the upstream simulator.
- Stage A (Round 44) verified the pipeline end to end on an A6000 (2 episodes per model, about 161 to 183 s of planning per episode, peak GPU 14.5 to 15.7 GB).
- Stage B (Round 45): **61 of 96 episodes succeeded (63.5%)**. Non-planning controls on the same pairs (start state, zero action, random actions) succeeded in 0 of 96; replaying the recorded dataset actions succeeded in 96 of 96 (reachability check; goals are defined by that replay, so it is not a learned baseline).
- The planner's own final objective tracks simulator success closely (AUC 0.96; 60 of 62 episodes with final cost below 0.15 succeeded, 1 of 34 above).
- Failures (35) all miss the position criterion; in 23 the block is near its goal and the agent is not.

## 2. The frozen 96-episode baseline
- Manifest committed before execution (`81df9fa`): upstream sequential start-goal sampling from seed 1, 96 episodes, **21 distinct source validation trajectories** (1 to 9 episodes each), per-episode environment seed, planner seed 20,000 + k, saved sampler states. All 96 cloud episodes matched it; a fresh restart at episode 48 reproduced episodes 48 to 60.
- The two Stage A pairs are episodes 0 and 1 by construction (not selected, not duplicated).
- Files: `stageB/manifest/`, `stageB/results/` (per-episode npz with planned and executed actions, start/goal/final frames and states, per-iteration costs; `per_episode.csv`; `analysis.json`), `stageB/controls_local/`.

## 3. Cost, uncertainty and reproducibility
- **Cost:** Stage B 4 h 10 min 20 s billable on one A6000 at $0.35/h, about $1.46 (two concurrent 48-episode blocks; median 282 s per episode shared, about 161 s alone). Stage A was smaller. Round 46 used about 29 minutes of local CPU and no cloud.
- **Uncertainty:** Wilson 95% 53.6 to 72.5%; cluster bootstrap over the 21 source trajectories 49.2 to 77.7% (the relevant interval). Per-trajectory success ranges from 0% to 100%. Differences below about 10 points between conditions are not resolvable at n = 96. The published 70.2 (2.8) lies inside both intervals; no reproduction or equivalence is claimed.
- **Reproducibility:** model, DINOv2 encoder (`b938bf1b…`) and dataset tree hashes recorded; dependency freeze kept. Disclosed deviations: PyTorch 2.14.1 / torchvision 0.29.2 instead of the upstream pins; visualisation-only heads removed; planner noise re-seeded per episode (planner settings unchanged).
- All JW01 results are exploratory and on validation data; any confirmatory claim needs independent evaluation data.

## 4. Negative action-retrieval results (Round 46)
- Stored Stage B action sequences, retrieved by frozen-embedding plus proprioception similarity (random, initial state plus intended goal, initial state plus achieved outcome, initial state only) from banks of 25 episodes of other source trajectories (successful-only, unsuccessful-only, mixed), executed open loop: **0 to 2 of 96 successes** for every non-oracle rule; random retrieval 0/96.
- No difference between successful-only and unsuccessful-only banks; none between outcome-keyed and goal-keyed retrieval. Goal- or outcome-keyed retrieval lowered agent-position error (43 to 85 px against random) but not block error. The pre-declared decision rule was not met; the proposed warm-started CEM experiment was not run (owner decision, Round 47).

## 5. Limits of the oracle comparison
- The oracles are bounded by the bank: O_best is the best of only 25 open-loop sequences recorded under different start states and T-shapes (4 to 5 of 96), and only 7 of 96 queries had any successful sequence among all their candidates. This bounds open-loop transfer from this small bank, not retrieval in general.
- O_priv uses privileged simulator state but the same open-loop execution, so it cannot exceed the bank's coverage either.
- Full CEM (61/96) is a reference, not a compute-matched comparison: CEM evaluates 9,000 candidate sequences with the world model and replans nothing within the 30 executed steps of one plan; retrieval evaluates none.

## 6. Questions that remain untested
- Whether experience-conditioned predictive reasoning (memory inside the predictor or planner, closed-loop) improves planning beyond action retrieval.
- Larger or denser memory banks, closed-loop or chunked reuse, sub-goal reuse (as in Metro-WM).
- Why the 23 agent-position-dominated failures occur (planner optimisation versus model error); not pursued as a primary direction (owner decision).
- Any evaluation on independent data, other environments (Wall) or other seeds.
