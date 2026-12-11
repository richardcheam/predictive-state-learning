# OC01 Round 36 — Stage 1 baselines executed: G0 passed, G1 passed

## What we found (plain language)

1. **The ordinary models work.** Small pixel predictors trained on one task predict the next three frames of arm and object motion much better than just repeating the last frame: about 52% less error on the drawer task and 64% less on the pick-place task, in the pixels that actually change. They are blurry, but they follow the arm.
2. **They use the actions.** Removing the action input makes them clearly worse, by 27 to 28% on contact windows in pick-place and by 11.5% in the drawer task. In the drawer task the effect is weak and uneven (seed 2 gains only 3.7%).
3. **Matched-start alternative actions:** given the same starting state, the models' predicted hand displacement tracks the true displacement across different action choices (correlations 0.63 to 0.76 for the drawer model on the drawer branches; 0.45 to 0.73 for the pick-place model on its branches). The action-blind models cannot respond by construction (correlation 0). One seed (pick-place, seed 1, 0.446) is below the 0.5 line.
4. **Mostly hand kinematics, some object dynamics.** The models are better in free hand motion (54% and 71% improvement) than in contact windows (49% and 61%), and the proprio head halves its error against the action-blind controls, so most of what is learned is arm motion. But there is evidence of drawer-specific knowledge: the drawer model improves drawer-moving windows by 44 to 51% over copy-last, whereas models that never saw the drawer (pick-place) get between minus 6% and plus 3%. For the block, the drawer model reaches only 24 to 31% on block-moving windows (carrying the block moves the arm) versus about 60% for the block model. I could not measure object dynamics separately from arm motion with the object probes (see limits).
5. **Sequential learning causes severe forgetting.** After fine-tuning on pick-place, the drawer error rises by **55% on average (48% to 60% across seeds)**. The loss is concentrated in drawer motion: improvement over copy-last on drawer-moving windows falls from 44 to 51% to 2 to 10% (about what a model that never saw the drawer gets), while free hand motion keeps about two thirds of its benefit (49 to 57% down to 29 to 35%). So the model forgets how the drawer moves far more than how the arm moves.

Both locked gates passed, so the compatibility question is scientifically motivated: forgetting exists, is large, and is mostly object-specific. This does not show that any compatibility method fixes it.

## Verdicts against the locked criteria (3 seeds; intervals are conditional on the trained seeds)

| Criterion | Result | Verdict |
|---|---|---|
| G0.1 improvement over copy-last, h3, A | seeds 53.4, 56.0, 48.0%; mean 52.5% (CI 51.1 to 54.0) | pass |
| G0.1 same, B | 64.7, 62.7, 64.3%; mean 63.9% (62.5 to 65.5) | pass |
| G0.2 over action-blind, contact windows, A | 15.6, 15.2, **3.7**%; mean 11.5% (9.6 to 13.4) | pass on the locked seed-mean rule (mean at least 10%, lower bound above 0); one seed is below 10% and the CI straddles 10 |
| G0.2 same, B | 30.2, 24.4, 28.4%; mean 27.6% (26.3 to 29.0) | pass |
| G0.3 branch hand-displacement correlation, contact groups: Aonly on A | 0.69, 0.63, 0.63 | pass |
| G0.3 Bonly on B | 0.73, **0.45**, 0.67; mean 0.61 | pass on the seed-mean reading; one seed below 0.5 |
| **G0 overall** | | **pass**, with the two seed-level shortfalls above |
| G1 increase of A error after FT on B | 56.7, 60.3, 48.0%; mean 55.0% (48.7 to 63.2), every seed above 10% | **pass** |

**Interpretation notes.** The locked text did not say whether G0.3 applies per seed or to the seed mean; I applied the seed mean, as for G0.1 and G0.2, and report seed values openly. The intervals resample evaluation episodes within three trained models; they say nothing about re-training variation.

## Limits that matter

- **Object probes could not measure object dynamics.** Probes trained on real-frame latents do not transfer to the model's predicted latents (error 0.94 on drawer position against 0.001 for real latents): the predicted latent lives off the encoder's own latent manifold, because nothing ties it to the encoder. The block probe is also weak even on real latents (floor error 0.0078 against 0.0094 for copy-last, so a 3-step block displacement is below its resolution). Drawer and block prediction is therefore assessed through pixel error in regimes, not through the probes.
- **Stationary-frame control is empty.** No window had fewer than 0.1% moving pixels, so hallucination on static scenes was not tested.
- **Blurry predictions** (mean-squared-error training); worst windows have little true motion and the model smears or displaces the arm (see `stage1_results/examples_*.png`).
- **Forgetting has no step-matched A-continuation control**, as stated in the protocol; the fine-tuning model also saw an image distribution without the drawer, so the loss mixes capability loss and appearance shift.
- **C (not blind, descriptive, single-task models, no routing):** Aonly 38.8%, Bonly 19.3% and FT 22.8% improvement over copy-last on all C windows; drawer-moving 34, 13 and 15%; block-moving 27, 17 and 20%; placement into the drawer 45, 34 and 34%. Neither model has both skills; C is dominated by arm motion. Nothing here tests reuse.
- G0.3 checks hand displacement; drawer and block responses to alternative actions are not evaluated (the drawer branch effect is only about 6 mm).

## Execution record

- Code: training and evaluation unchanged since the lock `d3b4e6d`, plus engineering additions (examples mode, per-session step accounting, guarded G1 section in the report step) committed before and during the run. Hyperparameters, steps (6,000 per phase), thresholds untouched.
- G0: 12 trainings (Aonly, Bonly, two blind controls; seeds 0 to 2) run as three parallel seed processes at about 21.6 steps per second each, 4.7 to 4.8 minutes per phase; 12 evaluations; examples. G1: three FT runs from the existing Aonly checkpoints and their evaluations. 90,000 training steps in total (72,000 + 18,000). Peak VRAM about 1.5 GB per process.
- **Cloud spending (computed from billable time at $0.35 per hour, not read from billing):** session 1 from 11:06:54 to 11:41:35 CET (34 min 41 s), about $0.20; session 2 (G1) from 11:42:26 to 11:51:28 (9 min 2 s), about $0.05; plus the Round 35 dry run about $0.02. Round 36 total about $0.25, under the $1 target and the 2.5-hour limit. Both instances were deleted after results were downloaded; `tnr status` returned an empty list three times after each deletion. Credit not verifiable from the CLI: please read the balance (expected about $6.1 from $6.34 minus all runs).
- Preserved: checkpoints (15 files with SHA-256 in `stage1_results/checkpoint_sha256.txt`) and logs in `~/oc01_stage1_artifacts/` (outside the repository, 171 MB); eval JSONs, `report.json`, `g0_analysis.json`, learning curves and examples in `research/experiments/OC01/stage1_results/`. Training curves are training losses only; the protocol has no validation curves.
- Round 36 did not run FZ, RP, Joint or any compatibility method.
