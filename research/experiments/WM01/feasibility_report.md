# WM01 — feasibility of studying contextual information relevance in pretrained world models (Round 28 assessment)

Status: assessment; no training, no custom simulator, no paid compute. E01 remains closed. Date 2026-12-11. Code: [lewm_baseline.py](lewm_baseline.py); results: [lewm_baseline_results.json](lewm_baseline_results.json) and `_rows.csv`.

## 1. Verdict

**Conditionally feasible, with high novelty risk.** Inference with the official LeWM PushT checkpoint and paired-world generation with controlled hidden dynamics both run locally on the M1 (8 GB, no GPU) in under a minute. Official evaluation, retraining and PokeWorld experiments do not. The broad question (diagnosing failures, probing what latents contain, adapting selectively) is already occupied by the papers below; only one narrow question appears unoccupied (section 5). I recommend at most one bounded, no-training experiment, and only if the owner accepts the novelty risk.

## 2. Practical feasibility (measured unless marked)

- **Official code** (`lucas-maes/le-wm`, commit `8edfeb3`, MIT): ViT-tiny encoder (192-d CLS embedding, patch 14, 224 px) with projector; 6-layer causal predictor with AdaLN action conditioning over 3 context frames; frameskip 5 (10-d action blocks); objective MSE next-embedding + 0.09 SIGReg. History mechanism: sliding window of the last 3 embeddings.
- **Install:** `uv` + Python 3.10 + `stable-worldmodel[train,env]` succeeded in 18 s; venv 2.3 GB (kept outside the repo); torch 2.14.1 with MPS available. No pinned environment in the repo.
- **Checkpoint:** `quentinll/lewm-pusht`, `weights.pt` 72.3 MB (sha256 `48938400…b607`), loaded with `weights_only=True` (a plain state dict; no pickled objects needed). 18.03 M parameters. **Two friction points:** (a) the checkpoint uses transformers-4 ViT key names while the current dependency stack resolves to transformers 5, so strict loading needs a pure key renaming (no numerical change; downgrading transformers breaks `stable_pretraining` via `huggingface_hub`); (b) `eval.py` hard-codes CUDA and EGL, and the README's conversion snippet was not run.
- **Not feasible locally:** the PushT training/eval dataset is a 13.1 GB compressed HDF5 archive (23 GB free disk); official CEM evaluation needs it. Training LeWM is described as a few GPU-hours. I did not download the dataset or evaluate planning success.
- **Consequence of the missing dataset:** the action z-score statistics are unavailable, so the action input scale was calibrated on 12 disjoint development seeds (one nuisance scalar, grid 0.25 to 32, interior minimum at 4; coarse). Numbers below are therefore **not a reproduction of the official evaluation**.
- **Resource use:** baseline run 46 s wall, peak RSS 0.54 GB, CPU only, no GPU, no paid compute.

## 3. Baseline inference (what was actually run)

Design declared in the script header before running: official checkpoint unchanged; four worlds with identical start state and identical open-loop actions (paired): default, damping 0.3, damping 0.05, block centre-of-gravity +20 px; 32 evaluation seeds, 8 model steps (40 env steps), teacher-forced one-step latent prediction from 3 context frames; copy-last latent error as reference. Descriptive only: no confidence intervals (seeds are clustered; n = 192 steps per world).

**Simulator controls.** `PushT` exposes damping (default **0.0**, i.e. quasi-static pushing; my variations add momentum), block centre of gravity, scale, colours and start state; **mass is hard-coded and friction is not exposed.** Verified over 12 seeds with identical actions: agent trajectories are identical across worlds (0.0 px difference); mean final block displacement differs from default by 218 px (damping 0.3), 139 px (0.05) and 61 px (cog +20). **First-frame pixels are identical for the damping worlds but differ for the cog world (max pixel difference 136):** damping is a hidden dynamic property, the cog shift is visible in the rendering and so is not hidden.

| world | one-step latent error | copy-last error | ratio |
|---|---|---|---|
| default | 0.054 | 0.198 | 0.27 |
| damping 0.05 | 0.133 | 0.214 | 0.62 |
| damping 0.3 | 0.193 | 0.248 | 0.78 |
| cog +20 | 0.060 | 0.195 | 0.31 |

Observations: (1) the pretrained predictor beats copy-last in the training-like world and loses most of its advantage when hidden momentum is added; the visible cog shift barely changes the error. (2) The effect is not monotone in the damping value (0.3 worse than 0.05); I do not explain it. (3) Informative versus uninformative histories: I labelled steps "moving/static" by block motion in the *default* world (privileged, analysis only; the model sees pixels and actions only). The paired error increase is larger on moving steps (damping 0.3: +0.158 versus +0.111 static; damping 0.05: +0.104 versus +0.043) but is already positive on static steps, so the contrast is **confounded** (the block may move in the altered world). It is not a clean informativeness test. (4) Nothing here shows what the latent encodes; no probes or interventions were run.

## 4. Prior art (read this round; HTML versions via subagent reports; unread parts noted)

| Paper | What it already establishes | Overlap with the proposed question |
|---|---|---|
| Wasinger, Götz, Castro, arXiv:2612.07580 (NeurIPS workshop) | On a self-trained LeWM-style model in PushT (colour, scale, cog shifts): detection by planner-outcome ranking needs simulator rollouts; raw one-step error "does not separate the two failures"; static decodability "registers a shift without locating it"; staged diagnosis by frozen probe, intervention and one-module adaptation. Procedure designed on the shifts it tests. No code link found. | **Very high**: generic diagnosis on LeWM-style PushT |
| Min et al., arXiv:2610.05550 | Across LeWM, PLDM, PreJEPA, DreamerV3, DINO-WM: the component dominating prediction error need not be the one whose repair improves action selection; oracle repairs are non-deployable; closed-loop gains unconfirmed. Appendices not read. | High: low error can mislead |
| Tan et al., arXiv:2607.27017 | PokeWorld (hidden mass, drag, stiffness): prediction targets shape latent content; "readable is not the same as used"; probing and interventions with prescribed actions; adaptation and data selection not studied. Code released (MIT, repo `tantansir/latent-world-model-identifiability`) but **no datasets or checkpoints, no pinned environment, CUDA assumed**; arXiv holds an earlier revision. | High for encoded versus used |
| Suliga et al., arXiv:2611.13592 | Few-shot residual adapters on a frozen V-JEPA-2-like model (hidden CoM, friction; 3 episodes): adaptation works, but the correction's physical content is not identified and the data are the planner's own rollouts. No code link found. | Selective adaptation occupied; data selection not studied |
| Wang et al., arXiv:2606.26025 (abstract only read) | Robot infers system variables from a short task-agnostic interaction history before acting. | Context-from-history occupied; body unread |
| Wagenmaker, Simchowitz, Jamieson, arXiv:2102.05214 (body partly read) | Linear systems: exploration chosen to minimise a task-weighted error is instance-optimal; certainty-equivalent decisions. | Task-guided experience selection is established in the linear case |

Related E01 findings that remain relevant: prediction objective and decision relevance can dissociate (Round 6, Round 25 frontier, arXiv:2611.03414, 2612.15300). Venue and version caveats: several of these are workshop papers or preprints with earlier revisions; I could not confirm every figure.

## 5. Scientific opportunity and its limits

The requested taxonomy: (i) never observed, (ii) observed but not encoded, (iii) encoded but used incorrectly, (iv) previously useful but no longer applicable. **They are not identifiable from prediction error alone**: Wasinger et al. and Min et al. show error registers shifts without locating them, and Tan et al. show readable is not used. What would separate them is a set of *paired* tests: (i) is determined by the history (does it contain any contact event that distinguishes the hidden values? checkable only with simulator access or paired worlds), (ii) by probes on frozen embeddings, (iii) by interventions on what the predictor receives, (iv) by a change of the world between contexts. Only (i) is cheap and model-free; (ii) to (iv) need probes or interventions that prior work has done on other models.

**Narrow gap that appears unoccupied (provisional; no systematic search was done):** whether a *deployable* signal computed from a pretrained model's functional content (no simulator rollouts, no privileged parameters) predicts which additional experience would reduce uncertainty about a hidden property, compared with simply measuring contact. The papers above either use simulator outcomes (Wasinger), non-deployable oracles (Min), prescribed actions (Tan) or the planner's own data without selection (Suliga).

**Reasons to reject:** the generic framing is occupied; the sharper question may reduce to "contact tells you the hidden property", which is true by construction in PushT; one pretrained model, one environment, one checkpoint, no official data; the closest competitor already ships similar procedures; PokeWorld has no released data or checkpoints and CUDA-only training, so it is not a cheap alternative here (it does offer more suitable hidden properties: mass, drag, stiffness, and touch).

## 6. Recommended next experiment (not run; needs owner approval)

**WM01-A, no training, local, about one CPU-hour.** In PushT with the official checkpoint and paired damping worlds (hidden at frame 0, agent trajectory unchanged), on at least 200 seeds with action-block histories of varied content: (1) compute the ground-truth informativeness of each history as the paired latent or pixel divergence between the two damping worlds under identical actions (simulator-side); (2) compute deployable model-side signals (one-step error ratio to copy-last in a single world; predictor sensitivity to the action input) without simulator access to the other world; (3) test whether these signals predict (1) beyond a contact indicator, with clustered bootstrap intervals over seeds and a shuffled-label control. **Pre-registered falsification:** if the model-side signals add nothing beyond contact, stop the direction. A frozen linear probe of damping from context embeddings (ridge, closed form) would be an optional second step and counts as analysis, not model training, but needs explicit approval. Calibrating the action scale against the official dataset statistics would remove the only unverified input assumption.

**Hardware if the owner wants more:** official data and training need a single 16 GB+ CUDA GPU and about 40 GB of disk; PokeWorld training likewise (CUDA, bf16). Not recommended before WM01-A.
