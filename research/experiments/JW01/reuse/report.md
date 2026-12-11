# JW01 Round 46 — goal-independent experience reuse: local action-retrieval test (exploratory)

**Plain-language result.** Retrieving a stored Stage B action sequence and executing it open loop does **not** solve new Push-T goals. Across three memory-bank types and three non-oracle retrieval rules, 0 to 2 of 96 queries succeeded (random retrieval: 0/96 in every bank). Even the hindsight-best of the 25 stored sequences, an oracle upper bound, succeeded in only 4 to 5 of 96. For reference only (not compute-matched), full CEM succeeded in 61/96. What retrieval did do is move the **agent** closer to its goal position when the goal or the achieved outcome was part of the key; it did not move the block. That is a proprioception-driven effect, not evidence of useful physical transfer. The pre-declared decision rule (success above 10% and a paired difference from random retrieval that excludes 0) is **not met**.

## Setup (frozen in `protocol.md`, committed at `9822740` before any transfer rollout)
96 Stage B episodes (21 source trajectories) act as queries. Memory comes only from other source trajectories (leave-one-trajectory-out), K = 25 items per bank: successful-only (S), unsuccessful-only (F), mixed (M, natural 64% successful). One similarity rule (squared distance on frozen DINOv2 ViT-S/14 embedding plus agent proprioception), top-1, no sweep. Rules: R1 random, R2 initial state + intended goal, R3 initial state + actually achieved outcome of the memory, R4 initial state only. Labelled oracles: O_priv (R3 with privileged simulator state) and O_best (best of the bank in hindsight). Retrieved 30x2 actions run unmodified in the upstream simulator from the query's start with its own T-shape. Self-replay of Stage B actions reproduces Stage B final states exactly (max difference 0). Cost: about 29 minutes of local wall time on the M1 (5,890 rollouts), no cloud, no training.

## Results (successes of 96; 95% cluster interval over 21 source trajectories)
| Bank | R1 random | R2 init+goal | R3 init+outcome | R4 init only | O_priv (oracle) | O_best (oracle) |
|---|---|---|---|---|---|---|
| S successful only | 0 | 2 (0–5%) | 2 (0–5%) | 2 (0–5%) | 1 | 4 |
| F unsuccessful only | 0 | 0 | 0 | 0 | 0 | 5 |
| M mixed | 0 | 1 | 1 | 1 | 2 | 5 |
Controls: start state 0/96; zero and random-normal actions 0/96; full CEM 61/96 (reference, not matched).

Median errors (px; angle rad); start configuration: agent 135, block 25.
| Bank / rule | agent | block | angle | agent improved vs start | block improved | all three improved |
|---|---|---|---|---|---|---|
| S R1 random | 161 | 34 | 0.43 | 30% | 53% | 8% |
| S R2 init+goal | 92 | 35 | 0.30 | 73% | 55% | 23% |
| S R3 init+outcome | 91 | 36 | 0.29 | 73% | 54% | 23% |
| S R4 init only | 128 | 27 | 0.29 | 49% | 65% | 22% |
| F R3 init+outcome | 108 | 31 | 0.33 | 64% | 57% | 20% |
| M R3 init+outcome | 107 | 33 | 0.31 | 64% | 57% | 21% |
(Full table, all banks and rules, in `results/reuse_analysis.json`.) For comparison, Stage B CEM had median agent error 5.6 px and block error 4.4 px.

Paired differences (cluster bootstrap): **agent error** versus random retrieval is lower by 85 px (CI 61–107) for R3 in the successful bank, 43 px (27–59) in the unsuccessful bank, 69 px (45–95) in the mixed bank; versus init-only (R4) R3 is lower by 49 px (34–64, S) and 25 px (16–35, M) and not distinguishable in F (8 px, CI −20 to 2). **Block error** differences from random are within noise in every comparison (for example S/R3 +3.7 px, CI −4 to 12) and R3 versus R2 shows no difference. Only 0 to 3% of retrievals land the agent within 20 px of its goal position. Memories were reused broadly (44 to 56 distinct memories of 96 for S and M, 25 to 28 for F, with up to 14 queries sharing one memory), so this is not one memory dominating.

## What this does and does not show
- **Not shown:** that failed experiences are more informative (the unsuccessful-only bank did not beat the successful-only bank; success 0 versus 2 of 96, not distinguishable), or that outcome-keyed retrieval beats goal-keyed retrieval (R3 and R2 are equal on every measure; in the successful bank they nearly coincide by construction, since successes achieve their intended goal).
- **Shown (weakly, descriptive):** goal- or outcome-conditioned keys steer the agent toward its goal position more than random or initial-state-only keys. This is plausible from the agent-position proprioception in the key and is not shown to involve any physical or predictive understanding. It matters little because CEM already repositions the agent well (median 5.6 px).
- **Why the ceiling is low:** an open-loop 30-step sequence recorded from a different start, goal and T-shape has no feedback to correct for the layout; even the best-in-hindsight of 25 candidates reaches 4–5%, and only 7 of 96 queries have any successful sequence among all their candidates. This is a statement about open-loop transfer from a 25-item bank of 96 episodes from 21 trajectories, not about experience reuse in general. A negative result here does not establish that other forms of predictive experience reuse are impossible; larger banks, closed-loop use of memory, or memory used inside the planner were not tested.
- All results are exploratory and on the same 96 validation episodes (21 trajectories). Any confirmatory claim needs independent evaluation data.

## Closest prior art (abstract-level; two full texts read only in part, as noted)
Retrieved from arXiv by a fetch subagent; I did not read the bodies of 2612.08301 and 2611.39342, and the body-level details of 2609.31868 and 2611.38780 come partly from an automated summary.
- **LeMémoire (2611.38780):** a JEPA predictor conditioned on a memory of its own executed transitions (latent history, next state, surprise), with no goals or success labels in memory; PushT, Reacher, OGBench-Cube; reports 50% to 72% out-of-range PushT success and beats AdaJEPA. It is about adapting the **dynamics**, not retrieving action sequences. Closest on "experience conditions a JEPA predictor".
- **Metro-WM (2609.31868):** a non-parametric graph over recorded frames from demonstrations or random-action trajectories; cross-episode bridge edges; real recorded frames become sub-goals for CEM; PushT, Cube, TwoRoom, Reacher. It reuses stored experience without success labels, but as sub-goals, not actions. Closest on "reuse independent of success".
- **RS-JEPA (2611.39342):** a hierarchical planner whose upper level learns where its lower-level planner actually lands (trained on executed pursuits and their hindsight relabels); a prior learned from past plans warm-starts the search; LIBERO, RoboCasa. Closest on "hindsight relabelling plus warm start", but learned and in a different setting.
- **Action-efficient memory-augmented planning (2612.08301):** per-attempt memory of prediction-error corrections modulating candidate forecasts; within-attempt only.
- **Hindsight Experience Replay (1707.01495):** relabelling a trajectory with the goal it actually achieved so that failures yield learning signal (training-time, off-policy RL); I did not read its body here, the description is the standard one.
**Assessment.** Memory augmentation, hindsight relabelling and planning warm starts are all established. None of the four JEPA papers (as far as read) evaluates retrieving stored action sequences by achieved outcome for a frozen released world model's planner on Push-T, so the narrow question was not directly answered there; but it is a direct combination of established ideas, and the local result says its simplest form gives no behavioural benefit. **I do not claim novelty.**

## Follow-up and decision
- **Direction: do not invest further in action-level experience retrieval for Push-T.** The simple version fails clearly (at most 2% success; best-in-hindsight 5%), the one visible effect is on the agent channel that CEM already handles, and the "failed experiences are more informative" idea gets no support.
- **Follow-up intervention: none is justified by this evidence.** For completeness, the only matched-budget design consistent with the question would be CEM whose initial sampling mean is warm-started from the retrieved sequence, same 30 iterations x 300 samples, paired on the frozen manifest, against the existing Stage B CEM. Measured Stage B throughput gives about 4 h 10 min and about $1.46 per 96-episode arm on one A6000 (two processes sharing the GPU; about 161 s per episode alone, i.e. about 4.3 h sequential), so one new arm costs about $1.5 and the paired comparison needs only that one arm. I do not recommend running it: with CEM already at 61/96 and retrieval candidates that are poor starting points (best-of-25 5%), a warm start would need a large effect to be seen at n = 96 (differences below about 10 points are not resolvable), and it would still test only action retrieval, not predictive reasoning. Any confirmatory version needs independent evaluation data (not these 21 validation trajectories).
- **Remaining opportunity, stated without commitment:** the question whether experience-conditioned **predictive** reasoning (as in LeMémoire's memory-conditioned predictor) helps beyond retrieving actions is untested here and is covered closely by existing work; it would require training, which is outside this round.
