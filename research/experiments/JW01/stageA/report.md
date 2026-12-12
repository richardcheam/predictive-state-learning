# JW01 Stage A — GPU planning feasibility (Round 44): the official Push-T planner runs end to end on an A6000

**Result: feasible.** Both released Push-T checkpoints (JEPA-WM, DINO-WM) ran the unmodified upstream planning evaluation on matched start-goal pairs; simulator-state success was evaluated for every episode. Four episodes establish feasibility only: **no success rate and no model comparison is inferred.** The main finding for planning the rest of the programme is cost: **one episode takes about 170 seconds** on an A6000, three to five times my Round 43 estimate.

## Setup and reproducibility
- Upstream `facebookresearch/jepa-wms` at `13cf1d9c7e476f53c17714d2e0f1dc239a883ce0` (verified on the instance, `results/upstream_commit.txt`). Instance: one RTX A6000 (driver 610.43.02), Python 3.10.12 venv; dependency versions in `results/pip_freeze.txt` (torch 2.14.1+cu130, torchvision 0.29.2, numpy 1.26.4, gym 0.23.1, pymunk 6.8.0, nevergrad 1.0.12, timm 1.0.32, tensordict 0.15.7, decord 0.6.0; the repository's pins of torch 2.7 and torchvision 0.22 were **not** used, which could affect numerical details).
- Checkpoint SHA-256 (instance and Hugging Face LFS identical): JEPA-WM `9beca3ea…aeb`, DINO-WM `8ec9cb05…b550f81` (`results/hashes_ckpt.txt`). DINOv2 ViT-S/14 encoder weights came from torch hub at run time (no hash was recorded on the instance; the local copy used in Round 43 is `dinov2_vits14_pretrain.pth`, 97 MB). 
- **Dataset content identity is now established**, not inferred from size: the Hugging Face LFS record for `pusht/pusht_noise.zip` gives SHA-256 `442f5dee…da92` (2,785,304,515 bytes); my local OSF download hashes to the same value; and a sorted tree hash over all 18,718 extracted files on the instance (OSF download) equals the local tree hash (`a0b90fa8…a7ca`). The instance zip itself was deleted before it could be hashed, which is why the tree hash is the check.
- Data structure: `pusht_noise/{train,val}`; per episode an mp4 plus state, action, proprioception tensors; evaluation start-goal pairs are drawn from the **validation** split as 31-frame segments (goal is the state 30 environment steps after the start).
- Pairs (identical for both models, same seed 1, goal source `dset`): **episode 0: validation trajectory 7, offset 47; episode 1: trajectory 18, offset 48** (episode seeds 1 and 2). Initial observation, goal observation and goal state arrays are bit-identical across the two models (checked).
- Effective configuration = the upstream paper configs `pt/jepa-wm/…alpha0.1_ep96_decode.yaml` and `pt/dino-wm/…` with exactly five fields changed (see `configs/` and the diff in the Round 43 plan): output folder and tag, local checkpoint path, `eval_episodes: 2` (96 upstream), `decode_each_iteration: false` (true), and `heads_cfg` reduced to an empty architecture list (image and state decoder heads removed). Everything else is upstream: CEM, 30 iterations, 300 samples, 10 elites, horizon 6, 6 actions executed, L2 objective, alpha 0.1, context window 2, frameskip 5, `succ_def: simu`, seed 1. A driver (`jw01_run.py`) wraps the upstream evaluator to record outputs; it only observes (it does not alter arguments or results).
- **The two disabled items do not affect action selection or success.** Code evidence: the heads are consumed only by `EncPredWM.decode_unroll`, which the planners call only when `decode_each_iteration` is true (`planner.py` lines 194, 325, 451, 632); the objective (`objectives.py`) uses encoder and proprio embeddings only; success is `PushTWrapper.eval_state` on simulator state. A paired with/without-heads run was not made (it would need the unreleased state head), so this is code-level, not an empirical check.

## Measurements (one A6000; planning is one CEM call per episode, 30 iterations × 300 samples; 30 simulator steps executed)
| | model load | planning wall time | peak GPU memory | final simulator error (position / angle) | success |
|---|---|---|---|---|---|
| JEPA-WM ep 0 (traj 7) | 7.2 s | 183.2 s | 15.6 GB | 84.9 px / 1.61 rad | no |
| JEPA-WM ep 1 (traj 18) | | 169.3 s | 15.7 GB | 5.7 px / 0.07 rad | **yes** |
| DINO-WM ep 0 (traj 7) | 2.3 s | 161.3 s | 14.5 GB | 86.0 px / 1.65 rad | no |
| DINO-WM ep 1 (traj 18) | | 160.7 s | 14.6 GB | 112.4 px / 0.03 rad | no |

Success was recomputed independently from the saved final and goal states with the upstream rule (position error < 20 and angle error < π/9) and agrees with the logged value in all four episodes. GPU utilisation was about 99% throughout. A full process (model load, two episodes, teardown) took 342 to 389 s.

**Planner objective.** In all four episodes the best candidate cost fell from 0.42 to 0.53 at iteration 1 to 0.12 to 0.31 at iteration 30, and the best-so-far curve improved (it is the running minimum of the per-iteration best; individual iterations were not monotone, 7 to 11 of 29 steps rose, as expected from CEM resampling and as permitted). Elite mean cost fell to within 1% of the best. See `results/planner_objective.png`.

**Actions were executed.** Each episode executed 30 simulator actions (6 planned × frameskip 5) of dimension 2. The agent's per-step displacement correlates with the executed action at 0.87 to 0.94 on both axes; the agent moved 19 to 128 px and the block 14 to 107 px; the simulator state trajectories are in `results/*_ep*.npz` and `observations.png` shows initial, goal and final observations. In the failed episodes the final latent cost was lower than at the start without the simulator goal being reached (JEPA-WM ep 0: cost 0.27, simulator position error 85 px), a reminder that latent cost is not task success; four episodes say nothing about how often.

## Cloud accounting
Instance created 18:13:19 CET, deleted 18:37:09 CET (**23 min 50 s, about $0.14 at $0.35/h, computed**; cap $0.25), outputs downloaded before deletion, `tnr status` empty three times. About 5 minutes (about $0.03) were lost to a polling loop in my supervision script that did not detect completion; the useful run itself ended 18:29. Credit and pricing: the CLI cannot read credit; $0.35/h per-minute pricing matched the previous measurements; you approved the budget. No credentials were uploaded, no purchase or auto-pay, no training. Cumulative cloud spend about $1.03.

## Stage B cost, from measured runtimes (not executed; needs separate approval)
Measured: planning 161 to 183 s per episode (mean 169 s), about 175 s per episode including process overhead. Planner work is fixed by the official settings (I did not test faster precision, which would change the evaluation), and the GPU was saturated, so parallel processes on one GPU would not help.
| Plan | Episodes | GPU time | Cost at $0.35/h |
|---|---|---|---|
| JEPA-WM and DINO-WM, 96 each (the upstream evaluation) | 192 | about 9.3 h | about $3.3 |
| Same, 48 each | 96 | about 4.7 h | about $1.7 |
| JEPA-WM only, 96 | 96 | about 4.7 h | about $1.7 |
| Controls (random actions, zero action; simulator only, no planning) | 2 × 96 | minutes | about $0.05 |
| Overhead (create, install, download, cleanup) | | about 12 min | about $0.07 |
Totals include overhead and controls: 96 + 96 episodes about **$3.4**; 48 + 48 about **$1.8**; one model at 96 about **$1.8**. At 96 episodes the binomial standard error of a success rate near 70% is about 4.7 points (paired comparison somewhat tighter), so Stage B can confirm that the pipeline reproduces roughly the published figures (JEPA-WM about 70%, DINO-WM about 66%) but cannot resolve a gap of that size between models; do not frame it as a model comparison. A cheaper alternative with real scientific value is to evaluate only JEPA-WM (the model later experiments would build on), with controls.

## Limits and open issues
Four episodes; the version of PyTorch differs from upstream pins; encoder hash not recorded; heads equivalence argued from code; planning time 3 to 5 times my estimate (the 8 GFLOP per predictor call estimate was too small or the GPU is inefficient on this workload; I did not profile). No Wall run, no replacement planner.
