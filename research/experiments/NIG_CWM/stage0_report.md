# NIG-CWM Stage 0 Qualification Report (Local/CPU, $0 Cloud Spend)

- **Date:** 2026-12-17
- **Branch:** `research/nig-cwm-kill-test` (branched from `research/contactworld-system-readiness` @ `c5303a668ebfaef40fc0a40a4a125d265c48c50a`)
- **Cloud Spend:** `$0.00` (local CPU execution only; zero external downloads)
- **Raw Metrics Artifact:** [stage0_results.json](stage0_results.json)
- **Status:** **STAGE 0 PASSED — HARD PAUSE GATE BEFORE STAGE 1**

---

## 1. Implementation Summary (`nig_cwm/`)

Standalone, frozen-encoder-agnostic PyTorch package:
- [whitening.py](../../../nig_cwm/whitening.py) (`50` lines): `LatentPreWhitener` computing empirical `mu_0` and symmetric ZCA whitening `W_0 = (Cov_nominal + eps_w I)^{-1/2}` strictly on nominal rollouts (`zero` test leakage).
- [model.py](../../../nig_cwm/model.py) (`146` lines total; `NIGCWM` class ~84 lines):
  - `GatedResidualPredictor`: `f_phi(z, a) + Delta_phi(z, a, u)` with `u`-dependent `sigmoid` mode gate and structural zero-knob enforcement `Delta_phi(z, a, u) = _delta_raw(z, a, u) - _delta_raw(z, a, 0)`.
  - `NIGCWM`: `O(r^3)` discounted Normal-Inverse-Gamma local-linearized online filter (`beta in {0.95, 1.0}`, `nu_0 = z_dim + 2`, learnable positive `gamma, s_0` via softplus), exact `torch.func.vmap(jacfwd)` Jacobian wrt `u`, Cholesky-stabilized updates (`jitter = 1e-6`), exact Woodbury innovation `q_k`, prequential `L_NIG-EB` objective, and Two-Factor counterfactual certificate `(z_cf, F1, F2)`.
- [baselines.py](../../../nig_cwm/baselines.py) (`136` lines): parameter-matched linear `ALPaCABaseline` (`f_phi(z, a) + B_phi(z, a) u`, Gaussian Empirical-Bayes NLL, `beta = 0.95`, constant global noise scale `sigma^2`) and `NominalPredictor` (`f_phi(z, a)`).
- [synthetic_witness.py](../../../nig_cwm/synthetic_witness.py) (`376` lines): 2D stick-slip + hidden wall synthetic benchmark and multi-seed evaluator.

---

## 2. Automated Unit & Sanity Checks (`tests/test_nig_cwm.py`)

Command: `python3 -m pytest --noconftest tests/test_nig_cwm.py -v` (`9 passed in 17.83s`)  
Existing E01 suite: `.venv/bin/python -m pytest tests/test_hardened_gates.py tests/test_requirements.py tests/test_round6.py tests/test_world_and_checks.py -q` (`61 passed in 228.21s`)

| Check | Specification Gate | Observed Result | Verdict |
|---|---|---|---|
| Woodbury Exactness (`d=64, r=8`, `beta in {1.0, 0.95}`) | `< 1e-5` vs dense `d x d` solve (+ Matrix Determinant Lemma `< 1e-4`) | Passed (`float64`, `jitter=1e-7`) | **PASS** |
| Zero-Knob Identity (`r in {4, 8}`) | `\|\|Delta_phi(z, a, 0)\|\|_inf == 0` identically | `0.0` identically | **PASS** |
| Pre-Whitener Nominal Stats | Mean `~0`, Cov `~I`, invertible on nominal data | Mean err `< 1e-5`, Cov err `< 1e-2` | **PASS** |
| `L_NIG-EB` Gradient Flow (`beta in {0.95, 1.0}`) | Finite loss & non-zero finite gradients through `vmap(jacfwd)` | All parameters non-zero & finite | **PASS** |
| Two-Factor Certificate Monotonicity | `F1 >= 0`, `F2 > 0`, `F1` drops on probed direction | Verified | **PASS** |

---

## 3. 2D Synthetic Stick-Slip + Hidden Wall Witness (3 Seeds: `[0, 1, 2]`)

Setup: 100 nominal episodes (`u_1=0.55, u_2=0.70`) for whitening only; 400 multi-world training episodes (`T=20`, no `(u_1, u_2)` labels); 100 in-range held-out episodes (`K=15` context, 8 paired counterfactual actions spanning stick/slip and wall/free-space); 100 unseen axis-swap OOD episodes. `r=4`, `beta=0.95`, `epochs=40`, AdamW (`lr=3e-3`, `weight_decay=1e-4`, `grad_clip=1.0`).

Parameter counts: **NIG-CWM `10,308`** vs **ALPaCA `10,464`** vs **Nominal `4,610`**.

| Metric | NIG-CWM (Mean) | ALPaCA (Mean) | Nominal (Mean) | Paired Diff / Threshold |
|---|---|---|---|---|
| Counterfactual Latent MSE (300 test eps) | **0.002585** | 0.010973 | 0.011263 | `-76.4%` vs ALPaCA (diff `+0.008389`, 95% CI `[0.007420, 0.009566]`) |
| Factor 2 OOD AUROC (Axis-Swap vs In-Range) | **1.000** (min `1.000`) | 0.500 | N/A | Gate `> 0.90` (**PASS**) |
| Factor 1 Diagnostic AUROC (`b` unprobed vs `x` probed) | 0.744 | N/A | N/A | Diagnostic (`f1_probed_x ~0.186`, `f1_unprobed_b ~3.616`) |
| Stability (`L_NIG-EB`, `\|\|J_k\|\|_F`, `gamma`, `s_0`) | Converged (`0` NaNs) | Converged (`0` NaNs) | Converged | `max \|\|J_k\|\|_F = 5.48`, `gamma = 0.575–0.632`, `s_0 = 0.331–0.344` |

### Per-Seed Breakdown

| Seed | `L_NIG-EB` (Init → Final) | Max `\|\|J_k\|\|_F` | Final `gamma` / `s_0` | MSE NIG-CWM | MSE ALPaCA | MSE Nominal | F2 AUROC (NIG / ALPaCA) |
|---|---|---|---|---|---|---|---|
| 0 | `29.87 → -21.68` | `5.48` | `0.588 / 0.335` | `0.003142` | `0.012256` | `0.012877` | `1.000 / 0.500` |
| 1 | `22.69 → -22.12` | `3.98` | `0.575 / 0.344` | `0.002800` | `0.010757` | `0.011257` | `1.000 / 0.500` |
| 2 | `29.20 → -22.69` | `4.32` | `0.632 / 0.331` | `0.001812` | `0.009907` | `0.009654` | `1.000 / 0.500` |

Note on Factor 1 diagnostic (`0.744` AUROC in Stage 0): in the synthetic `x`-only probe (`a_b = 0`), episodes whose initial state `b_0 > u_2` hit the hidden wall `b_{t+1} = min(b_t, u_2)` even with zero `b`-action, partially identifying `u_2` in those episodes (`f1_unprobed_b` remains ~19x higher than `f1_probed_x` in mean).

### Pre-Stage-1 Factor 1 Diagnostic (2026-12-17, Seed 0, `epochs=25`)
Targeted breakdown of the seed-0 `x`-only Factor 1 diagnostic (`AUROC = 0.7495` overall):
- **No sigmoid gate saturation at `u = 0`:** `sigmoid(mode_gate)` at `u = 0` had mean `0.510` (range `[0.198, 0.806]`) on `a_probe_x` and mean `0.533` (range `[0.205, 0.878]`) on `a_probe_b`.
- **Clean unprobed wall contact (`b_final + 0.54 > u_2` and `b_0 <= u_2`, `n = 31/100`):** Factor 1 AUROC = **`1.000`** (`f1_b` median `3.951`, mean `3.814` vs. `f1_x` median `0.156`).
- **Free-space sub-wall action (`b_final + 0.54 <= u_2`, `n = 63/100`):** True transition has zero sensitivity to `u_2` (`b_{t+1} = b_t + 0.6 a_b` independent of `u_2`), so `f1_b` stayed small (`median = 0.453`, `mean = 1.704`, `AUROC = 0.603`).
- **Already probed during `x`-only context (`b_0 > u_2`, `n = 6/100`):** `b` hit the wall even with `a_b = 0` (`f1_b` median `5.336`, mean `5.973`).

Locked Stage 1 Gate 1 threshold (`>= 0.85` distinguishing unprobed contact-mode counterfactuals from probed free-space transitions) remains unchanged.

---

## 4. Stage 1 Readiness, Cost Estimate & Pause Gate

- **GCP Cost Estimate (`research/platforms/gcp/plan.py cost`):**
  - `smolwam-l4` (1x L4, `us-central1`, 24 GPU-hours / 1,440 min, 100 GB disk, 1.0 GiB egress, `1.35x` overhead, `$0` credit offset): **`$23.51` gross estimate** (`$23.35` with `0` egress) — **within the `<= 24 GPU-hours` and `<= $30 USD` cap**.
  - Note: `taco-g4` at 24 GPU-hours estimates `$59.58` gross (exceeds `$30` cap), and standalone Cloud Batch G4 Spot is prohibited per protocol guardrail. Stage 1 should target headless Compute Engine `smolwam-l4`.
- **Comparator / Artifact Prerequisite Note:**
  - Live GitHub check on `SadmanPinon/lememoire` (`120bf9c45089ee17de86e78845c913b79ffa5c53`, 2026-12-01) confirms the official `LeMémoire` repository remains **project-page only** (no released code/weights as of 2026-12-17). Stage 1 will require a matched-capacity reimplementation of `LeMémoire`'s memory reader `R(M) -> e_hat` unless official code publishes before Stage 1 launch.
  - Frozen `LeWM` PushT checkpoint (`HazelNam/anygoal` @ `b27f9dac`) and training H5 (`quentinll/lewm-pusht` @ `655cd446`) carry the `weights_only=False` caveat noted in [component_registry.md](../../component_registry.md).

**Hard Stop:** Stage 0 is complete. Zero cloud GPU resources have been booted or billed. Waiting for explicit owner approval before launching Stage 1.
