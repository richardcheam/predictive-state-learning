# OC01 proposal — offline continual compositional predictive learning (Round 32)

Status: proposal for owner approval. No model training, no cloud instance, nothing purchased. Date 2026-12-11. Branch `research/offline-compositional-predictive`.

## 1. Verdict

Proceed to a **locally preparable, offline** experiment. The benchmark's CPU environments and scripted experts export trajectories (smoke test passed), so the online-RL cost disappears. **Expert-only data is not sufficient** for action-conditioned dynamics; the proposal adds perturbed-expert data from the same released expert code. ACWM-Phys is not used as the primary resource. The Thunder Compute MCP tools were **not visible in this session**, so live rates and instance controls are unverified; the price below comes from a web search and must be confirmed before any approval.

## 2. Smoke test (run on the M1, scratch venv, unmodified released code, branch `mujoco-cpu`, commit e5e4c27)

- Install: mujoco 3.1.2, numpy 1.26.4, gymnasium 1.1.1 etc. in a scratch venv, no GPU packages, installed cleanly. `MUJOCO_GL=glfw` works on macOS (`egl` is rejected by this mujoco build; the README's osmesa/egl path is Linux).
- `python -m metaworld.expert_policy.rollout --npz` ran for reach-xy, reach-xz, reach-xyz and pick-place-redblock (10 episodes each). The pick-place runs were still going when I wrote this; compo tasks and greenblock were not finished, so their data are **unchecked**.
- Record per episode: `image (T+1,128,128,9)` (three cameras), `proprio (T+1,7)`, `original_obs (T+1,39)` (privileged state, usable for evaluation only), `action (T,4)`. 74 MB for about 25 episodes with images; speed about 1.4 s per 35-step reach episode with rendering.
- **Coverage problem, measured.** Expert actions are narrow: the gripper action is constant (0) in reach tasks; in reach-xy the z action has std 0.013; pick-place has 3 distinct gripper values. A linear map from action to hand displacement explains only about 61–63% of variance in reach, because expert actions are a deterministic function of state (action and state are confounded). A model trained on expert-only data can learn "what the expert does next", not action-conditioned dynamics. Mitigation: replay the same expert policies with injected Gaussian action noise and random-action segments (a small wrapper around `make_expert`, not a new simulator), and keep expert-only data as a separate control.

## 3. ACWM-Phys (read from the paper and cards; code repository not verified)

Eight pixel-video environments (rigid, deformable, particle, kinematics), about 15k episodes, 5.18 GB, with in-distribution and one-axis out-of-distribution tests. Models are 200M–800M-parameter video diffusion transformers trained from scratch per environment on 8 H100s (100k steps), checkpoints released for DiT-S only. No state is provided, only pixels and actions; no sequential-learning protocol; no compositional split (the OOD splits shift one parameter such as rope length); the metric is pixel MSE/SSIM. **Unsuitable as the primary resource:** its splits do not measure compositional transfer, it has no independent state interface, and its models are far outside a $5 budget. Possible later use only as an out-of-benchmark check. Its data-collection procedure (random or expert actions) was not stated in the pages read.

## 4. Experiment

**Hypothesis (H).** A predictive model trained sequentially on task A then task B with an independent-interface compatibility constraint reuses A's dynamics on a held-out composite C with higher accuracy than first-task freezing, fine-tuning and replay at matched capacity, without privileged encoder pretraining.

**Tasks (no future-task access during training).** A: reach (arm motion without objects; reach-xy/xz/xyz). B: pick-place of a red block (object contact dynamics). C (held out, never trained on): the composite compo-pickplace-block or pick-place with the green block (arm kinematics plus object contact, plus a new colour). Final choices of C after checking the exports.

**Models.** Small convolutional encoder (64×64 inputs from the three cameras plus proprio) → 128-d latent; per-task dynamics module (action-conditioned residual MLP, 3 context steps) frozen after its task; prediction horizon 1 to 5 steps. About 1–3M parameters.

**Independent evaluation interface (not the latent loss).** Fixed *decoders* trained once on task-A data only to read observable state (hand position, gripper opening) from latents are not valid after the encoder changes. Instead, evaluate by **observable-space prediction**: each method outputs predicted future hand/gripper/object positions through a readout trained on the *current* encoder on the current task's data, then compare with ground-truth `original_obs` on held-out episodes. Compatibility is tested separately and functionally: old dynamics module A composed with the new encoder through the method's alignment map, then the same observable readout, scored against ground truth (task A held-out episodes). Privileged state is used only for these scores and for an explicitly labelled oracle control (state-input model).

**Conditions.** (1) ordinary predictive baseline trained jointly on A (sanity); (2) first-task frozen encoder; (3) fine-tuning; (4) replay (5% of A); (5) compatibility method: CaSSLe-style predictor distillation and BCT-style compatibility loss; (6) matched-capacity from-scratch model on C; (7) joint-training upper reference; (8) oracle state-input control.

**Measures.** (a) forgetting on A in observable-space error; (b) acquisition on B; (c) functional compatibility (composed old module on new encoder); (d) reuse on C: error at fixed small C-sample budgets (for example 0, 100 and 1000 C frames) against the matched-capacity scratch model, plus ablation of the A module; (e) separation from geometry: report alignment residual (CKA or Procrustes) but treat it as a diagnostic, not a success criterion, and add a control with the alignment map shuffled.

**Rejection criteria (declared now).** Stop and reject if: (i) the ordinary baseline cannot predict one-step observable state on A with error below a copy-last baseline by a clear margin; (ii) perturbed-expert data does not make action-conditioned prediction beat an action-blind model; (iii) fine-tuning shows no measurable forgetting on A (nothing to fix); (iv) the compatibility method does not beat replay and first-task freezing on C reuse by a margin and paired-bootstrap CI declared in the protocol before the main run (three seeds, 95% CI excluding zero); (v) the reuse gain disappears against matched-capacity scratch.

## 5. Closest prior art and novelty risk

Backward-compatible training and CaSSLe-style predictor distillation (applied to classification and contrastive SSL), continual world-model forgetting studies (2612.13298), and the benchmark itself (2609.22055). The only new elements are the offline continual setting for action-conditioned dynamics, the observable-space independent interface, and the composite-reuse test; this is closer to an empirical comparison than a new method unless condition 5 is modified, so the novelty claim is **weak** and the likely output is a calibrated negative or comparative result.

## 6. Cost (estimates; Thunder Compute MCP unavailable here)

Data generation and correctness checks are local (CPU hours, M1; tens of thousands of frames per task, a few GB). Training: three seeds × eight conditions × ~1–3M-parameter models on 64×64 images at tens of thousands of steps. My estimate is that **a first pilot (one seed, conditions 1–4 and 6) fits on the M1 in hours**, so cloud use is optional. If a GPU is wanted for the full three-seed grid, estimated 6–15 GPU-hours on an A6000-class card; a web search listed RTX A6000 at about $0.35/h (sources disagree, not verified), giving roughly $2–5 plus storage within the $5 target. These are unmeasured; measure step time locally on a short smoke run before any approval. Runtime limits, checkpoint recovery, automatic shutdown and result download must be scripted and tested against a dry run; no instance is provisioned.

## 7. Requests for approval

1. Approve generating the local perturbed-expert datasets and a short local timing smoke run (no cloud).
2. After that, approve the protocol with declared thresholds, then decide between local and cloud execution once the MCP is reachable and live rates are known.
