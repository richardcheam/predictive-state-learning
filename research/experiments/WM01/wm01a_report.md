# WM01-A report — predicting informative physical experience (Round 29)

Protocol: [wm01a_protocol.md](wm01a_protocol.md) (declared before any run, locked after the pilot and before the evaluation seeds). Code: [wm01a.py](wm01a.py). Results: [wm01a_results.json](wm01a_results.json). Frozen official checkpoint `quentinll/lewm-pusht` (`weights.pt` sha256 `48938400ae3464c9680731287f583a9cb516f55a8ec64ea13a91be47fb15b607`; repo commit `8edfeb3`), loaded with `weights_only=True` and strict key renaming; torch 2.14.1, transformers 5.20.2, stable-worldmodel from PyPI as installed on 2026-12-10 (no pinned environment exists upstream), Python 3.10.13, CPU. E01 remains closed.

## Findings in plain language

**The pre-declared success criterion was not met, and WM01-A is closed.** Before executing an interaction, the frozen model's predicted-latent-change signal (M1) picked interactions that were far more informative than random, but a trivial "how much commanded movement" baseline did better, and the model signal was clearly worse at ranking among interactions that actually touch the block.

- **Selection (P1, fraction of the random-to-oracle gap):** M1 0.29; strongest baseline (B4, observable-geometry contact times magnitude, chosen on calibration seeds) 0.38. Difference −0.09 (95% CI −0.15 to −0.04). Required: at least +0.10.
- **Ranking among contact interactions (P2, mean Spearman):** M1 0.24; strongest baseline (B1, total action magnitude) 0.53. Difference −0.29 (95% CI −0.34 to −0.23). Required: at least +0.10.
- M1 is above the shuffled-score control on both metrics (shuffled 95th percentile 0.045 and 0.038), so it is not noise: it carries real signal but less than simple physical heuristics.
- **Achieved informativeness** (pose divergence between damping 0.0 and 0.3, in pixel units): random 30.8, M1 66.5, strongest baseline 80.5, oracle 161.1.
- **Retrospective signal (R, prediction-error ratio after executing in the unfamiliar world):** ranks contact interactions well (P2 0.60, +0.07 over B1, 95% CI +0.02 to +0.13) but is below the declared +0.10 margin, and as a selector it is worse than random (P1 −0.20). Exploratory; it is the only signal that beat the best baseline on ranking among contacts, and it needs the experience to have happened already. No claim of prospective information acquisition.
- **Privileged diagnostics (not deployable):** knowing in advance whether the block will be touched gives P1 0.19, P2 0.00 (by construction it cannot rank among contacts); knowing the default-world block displacement gives P1 0.36, P2 0.48. So the simple deployable baselines (B1, B4) match what privileged motion knowledge gives.

## Technical evidence

**Design as executed.** 173 of 200 evaluation seeds (4000 to 4199) kept; 27 dropped by the pre-declared rule (the random warm-up touched the block, so histories would not be matched); 0 context-frame mismatches across the three worlds; P2 valid on 172 seeds. 24 candidates per seed (16 directed pushes, 8 non-directed), horizon 3 model steps (15 env steps), 54% of pilot candidates and 79% of directed pushes in contact; 2% of non-directed candidates in contact. Action scale 4 (existing coarse calibration from seeds 1000 to 1011). Pilot seeds 3000 to 3039 chose horizon, the baseline path coefficient (0.398) and the strongest baselines; evaluation outcomes selected nothing. The pilot analysis also showed the model signals' pilot values (M1: P1 0.41, P2 0.28); no definition, threshold or rule was changed after seeing them.

| signal (scale 4, pose reference 0.0 vs 0.3) | P1 | P2 |
|---|---|---|
| M1 predicted latent change vs null (primary) | 0.288 | 0.241 |
| M2 predicted latent path length | 0.328 | 0.467 |
| M3 perturbation sensitivity | 0.089 | −0.158 |
| R retrospective error ratio (needs execution) | −0.203 | 0.601 |
| B1 action magnitude | 0.383 | 0.526 |
| B2 duration | 0.021 | -0.207 |
| B3 observable contact likelihood | 0.171 | 0.021 |
| B4 contact × magnitude | 0.381 | 0.512 |
| privileged: actual contact | 0.190 | 0.000 |
| privileged: default-world displacement | 0.357 | 0.478 |

Secondary references (M1 P1/P2 against B1): damping 0.05 pair 0.26/0.24 vs 0.37/0.54; final-frame pixel divergence 0.42/0.10 vs 0.53/0.30; latent divergence 0.26/0.10 vs 0.34/0.32. The pattern is the same: M1 below the magnitude baseline on every reference.

**Scale sensitivity (reported, not selected on).** M1 at scale 2: P1 0.43, P2 0.34 (above B4 on P1 by 0.05, below B1 on P2 by 0.19); at scale 6: 0.20 and 0.005. The signal is strongly scale dependent, which is itself a limitation given that the true action normalisation is unknown (the official dataset statistics were not downloaded).

**Decision rule.** Required on both metrics: point difference at least 0.10, one-sided 95% lower bound above 0 (seed-level paired bootstrap, 10,000 resamples), above the shuffled-score 95th percentile. Result: none of the four difference criteria met; both shuffled-score criteria met. `M1_meets_decision_rule = false`.

**Interpretation.** M1 appears to separate predicted motion from no motion and ranks poorly among contacts. Why it fails is **not established**. One untested hypothesis is that the model does not represent damping; I make no claim that LeWM lacks such a representation (no probe or intervention was run), and the failure could equally come from the candidate family, the action scale, the signal definition or the reference. Action magnitude is a strong baseline partly because of the candidate family I built (two speeds, same horizon); the result is not evidence that magnitude is a good general heuristic. Divergence is not information gain, and nothing here concerns property identification, adaptation or transfer.

**Action scale (close-out, Round 30).** The primary result uses scale 4, fixed before the pilot. The scale 2 numbers (M1 0.43 and 0.34) are sensitivity analyses only: scale 2 was **not** selected retrospectively and is not a result of this experiment. No further scoring, probes or repairs were run.

**Limitations.** One checkpoint, one environment, one hidden property (damping), 173 seeds with 24 clustered candidates each; informativeness is defined by pose divergence; the proposal uses simulator state and a scratch default-world run to shape directed pushes; candidate proportions were not tuned; baseline B3 uses an approximate linear agent-path model. Pilot values of the model signals were visible before locking.

**Resources.** About 0.34 host CPU-hours in total (pilot 176 s; evaluation collection 766 s; analysis 180 s; two pilot-lock analyses not ledgered, estimated at most 120 s), CPU only, no GPU, no dataset download, no paid compute, no training or probes. Within the 1 CPU-hour budget. Raw per-seed arrays (about 18 MB) stay outside the repository; the seeds regenerate them.

## Prior art added (abstract-level reading from search results; bodies not read)
- **Plan2Explore** (Sekar et al., ICML 2020, arXiv:2005.05960): exploration by expected novelty measured as disagreement in an ensemble of one-step latent models, an information-gain approximation. Occupies model-based selection of informative future experience in latent world models; ours used a single frozen model without ensemble.
- **ASID** (Memmel, Wagenmaker et al., ICLR 2024 oral, arXiv:2404.12308): exploration policies trained to maximise Fisher information about physical parameters, followed by system identification. Occupies "which experience identifies physical parameters"; uses simulation and parameter models, not a pretrained latent model's functional content.
- **Diagnosing JEPA World Models with Action-Conditioned Predictive Consistency** (An et al., arXiv:2608.12939, 13 Aug 2026): ACPC compares predicted trajectories from clean and visually perturbed histories under identical actions and links the divergence to planning error. Our M3 is action-perturbation sensitivity, not the same quantity; M3 was the weakest signal here.

## Stop rule outcome and recommendation
WM01-A is closed; no repair cycle and no further experiments. The recommended follow-up applied only if M1 succeeded, so it is **not recommended**. The prospective model-side signals defined here do not add value beyond simple baselines in this setting. The retrospective ranking observation (R, P2) is recorded as exploratory and below the margin.
