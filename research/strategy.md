**Round 49: active experimentation paused; see [retrospective](retrospective.md). Scientific study resumed at [S01](study/README.md), without authorising new experiments. The strategy below is kept for reference.**

# Research strategy (current; the historical hypotheses are preserved in the decision log and the closed experiment reports)

**Round 43 reset.** The programme keeps its aim: predictive representation learning, knowledge reuse and autonomous behaviour. The methodology changes: start from an established world model that demonstrably plans toward goals (released JEPA-WM checkpoints, Push-T first, see `experiments/JW01/plan.md`) instead of developing another small predictive model from scratch. Small-model lines are closed: E01 (terminated), WM01-A, OC01 and LP01/LP02 (latent consistency objectives did not achieve functional interchangeability; latent similarity is not evidence of useful prediction; offset domination is neither necessary nor sufficient for failure; LP02 changes effective loss weighting and cannot isolate normalisation; the causes of LP01's failures remain unidentified).

**Order of work.** (1) Establish a working end-to-end planning baseline with the original planner settings and simulator-state success. (2) Only then ask how previously acquired predictive knowledge supports adaptation and reuse when goals or environments change; no intervention is chosen and novelty is not assumed. (3) Any contribution must improve a behavioural capability; representation analysis explains it.

**Rules.** No training, architecture work or paid compute without explicit approval; engineering checks are kept distinct from scientific evaluation; official planner settings are not weakened to obtain a success.
