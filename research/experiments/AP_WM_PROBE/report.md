# AP-WM Empirical Kill-Test Report (`AP_WM_PROBE`)

- **Date:** 2026-12-18
- **Branch:** `research/ap-wm-probe` (branched cleanly from `c5303a668ebfaef40fc0a40a4a125d265c48c50a`, Draft PR #18 head; completely isolated from `NIG-CWM` / PR #19)
- **Overall Verdict:** **`KILL`** (pre-registered hard kill rule triggered: Gate 2 failed at Spearman `rho = +0.017` vs `> +0.50` required; Gate 3 failed with clamped verifier OOD AUROC `0.333` / `0.556` vs `1.000` raw cosine distance)
- **Weight Regime:** Strictly frozen read-only weights (`polymathic-ai/walrus` 1.3B + `galilai-group/platonic-reasoner-physics` 33M BERT-S `jepa/`); zero backbone pretraining or fine-tuning, zero post-hoc threshold tuning.

---

## 1. Frozen Gate Summary (95% Paired Bootstrap CIs)

| Gate / Comparator | Pre-Registered Bar | Measured Value | 95% CI / Breakdown | Verdict |
|---|---|---|---|---|
| **Baseline Parity — Raw Bridge Top-5 Retrieval $R^2$** | Parity reference | **`-103.78%`** | RB `-201.05%`, SF `-6.51%` (Top-1: `-136.88%`) | Reference |
| **Baseline Parity — Raw Bridge Linear Readout $R^2$** | Reference | **`86.31%`** | RB `99.67%`, SF `72.94%` | Reference |
| **100-Shot Direct Supervised Ridge ($z_t \to \theta$) $R^2$** | Comparator | **`85.28%`** | RB `99.54%`, SF `71.02%` | Comparator |
| **Baseline — Raw Platonic Cosine Distance OOD AUROC** | Reference | **`1.000`** | `[1.000, 1.000]` (both full `20 vs 9` & rollout `6 vs 6`) | Reference |
| **Gate 1 — Test 1 Quotient Top-5 Retrieval $R^2$** | `>= +10.0 pp` vs raw | **`+30.08 pp`** (`-73.70%` vs `-103.78%`) | `CI [-27.78, +104.87] pp`; RB `-155.32%`, SF `+7.91%`; $\lambda^*_{\text{CV}}=100.0$; **Linear readout dropped `-24.32 pp`** (`86.31% -> 61.99%`) | **PASS (Top-5 bar)** / **Negative on readout** |
| **Gate 2 — Test 2 Orthogonal Clamping Monotonicity (`ctx4`, $H=5$)** | Spearman $\rho > +0.50$ | **`+0.017`** (median `0.000`) | `CI [-0.600, +0.633]`; `H=1`: `+0.076 [-0.500, +0.650]`; `H=3`: `+0.017 [-0.600, +0.633]`; `mean_argmin_dist = 1.45` decades | **KILL** |
| **Gate 2 Secondary (`ctx1_rep`, $H=5$)** | Diagnostic | **`0.000`** (median `0.000`) | `CI [-0.950, +0.950]`; `H=1`: `+0.050 [-0.850, +0.950]` | Null |
| **Gate 3 — Clamped Verifier OOD AUROC (`clamped_ratio`)** | `>= +15.0 pp` vs raw cos or `>= 0.90` w/ `CI_lo > 0` | **`0.333`** (**`-66.7 pp`**) | `CI [0.000, 0.667]`; gain CI `[-100.0, -33.3] pp` vs `raw_cos = 1.000` | **KILL** |
| **Gate 3 — Clamped Verifier OOD AUROC (`clamped_min`)** | `>= +15.0 pp` vs raw cos or `>= 0.90` w/ `CI_lo > 0` | **`0.556`** (**`-44.4 pp`**) | `CI [0.167, 0.889]`; gain CI `[-83.3, -11.1] pp` vs `raw_cos = 1.000` | **KILL** |

---

## 2. Scientific Diagnosis & Why AP-WM Failed Under Frozen Weights

1. **Continuous parameter information already exists linearly in Walrus features (`86.31%`), and corpus discretization + quotient concatenation hurt rather than helped continuous readout:**
   - Direct 100-shot supervised ridge (`z_t -> theta`) reached `R^2 = 99.54%` on Rayleigh-Bénard (`log10(Ra)`) and `71.02%` on Shear Flow (`log10(Re)`), `mean = 85.28%`.
   - The 100-pair linear ridge bridge to the 33M text JEPA preserved that continuous signal (`raw_e_readout_r2 = 86.31%`: RB `99.67%`, SF `72.94%`).
   - However, retrieving nearest discrete descriptions from the unpaired `1,266`-text corpus (`raw_bridge_top5_r2`) scored `-103.78%` (`-201.05%` RB, `-6.51%` SF) because discrete Prandtl/Schmidt/phrasing shifts alter cosine proximity inside the coarse corpus grid.
   - Test 1 within-trajectory quotient whitening (`[z_bar || delta_z]` with `best_lambda_cv = 100.0`, the maximum shrinkage grid value) raised discrete top-5 retrieval by `+30.08 pp` (still negative at `-73.70%`, CI spanning zero `[-27.78, +104.87] pp`) while **degrading continuous linear readout `R^2` by `-24.32 pp`** (`86.31% -> 61.99%`, SF collapsing `72.94% -> 25.26%`) and slightly lowering OOD cosine AUROC (`1.000 -> 0.983`).

2. **Orthogonal Subspace Clamping in frozen Walrus block `-1` (`block 40 of 40`) is off-manifold and non-monotonic (`rho = +0.017`):**
   - Across `ctx4` rollouts at `H=5`, per-trajectory Spearman correlations were bimodal coin flips (`[-0.90, 0.00, +1.00, -0.90, 0.00, +0.90]`), giving `mean_rho = +0.017` (`CI [-0.600, +0.633]`).
   - Crucially, clamping inside `blocks[-1]` before decoding **nearly tripled** normalized 5-step prediction error even when clamped at the exact true parameter (`|log10(theta_cand) - theta_true| = 0.0004`: `L1 = 0.0880` vs unclamped Walrus `0.0299`!). Even with `ctx1_rep` (`unclamped = 0.1948`), clamping at true `theta` stayed `0.1958` (`mean_rho = 0.000`).
   - Interpretation: a rank-8 linear text-inverted subspace `U_Theta` applied at block `-1` of a pretrained non-text-aligned PDE foundation model moves internal spatial-token activations off the decoder's learned manifold rather than cleanly intervening on physical parameters.

3. **Raw Platonic Cosine Distance already saturated OOD detection (`1.000`), while clamped rollout error was uncalibrated (`0.333` / `0.556`):**
   - Held-out `turbulent_radiative_layer_2D` was already `100%` separable from `rayleigh_benard + shear_flow` by raw Platonic cosine distance (`AUROC = 1.000 [1.000, 1.000]`).
   - Because clamping in `blocks[-1]` distorted both ID and OOD dynamics similarly (and TRL had higher baseline normalization variance), neither `E(h*)/E_unclamped` (`AUROC = 0.333`) nor `min_j E(h_j)` (`AUROC = 0.556`) discriminated OOD systems reliably.

---

## 3. Experimental Setup & Scope Fidelity

- **Pinned Public Assets:**
  - `galilai-group/platonic-reasoner-physics` (`MIT`) @ `341970240d2d6318598bb3b99648af5d8bdabfee`
  - `polymathic-ai/walrus` (`MIT`) @ `f8fd578e7d8a15d2e510d32d5952b9eddc37548c` (`walrus.safetensors` `5,144,892,644 B`, SHA-256 `8d96dc428879c51a9d979f3d855cf2843ebb3e29790190fab34226db8aeec194`)
  - Code bases: `PolymathicAI/walrus @ 73f2cf6b4c5871c8f5434802725b55666c66b5ab` (`MIT`), `PolymathicAI/the_well @ aac88c0b5eb9cbe4b7b2797eaaa550a43706fb44` (`BSD-3-Clause`)
  - `The Well` `data/test` (`CC BY 4.0`): `20` stratified RB files + `20` stratified SF files + `9` TRL files (`well_test_clips.h5`, `89` trajectories staged; `79` pre-selected for 3-pass BF16 extraction: `25 RB train + 10 RB held-out`, `25 SF train + 10 SF held-out`, `9 TRL OOD`; `100` exact train pairs across `2` spaced windows per train trajectory).
- **Test 2 Rollout Scope:**
  - `6` quantile-stratified held-out ID trajectories (`3 RB + 3 SF`) evaluated across `K = 5` parameter hypotheses (`RB log10(Ra) in {6.0, 7.0, 7.5, 8.5, 10.0}`, `SF log10(Re) in {4.0, 4.35, 4.7, 5.2, 5.7}`) at `H in {1, 3, 5}` in `ctx4`, plus `4` quantile-stratified ID trajectories (`2 RB + 2 SF`) in `ctx1_rep`, plus `6` quantile-stratified TRL OOD trajectories scored across `4` extreme ID hypotheses (`[RB 6.0, RB 10.0, SF 4.0, SF 5.7]`).
  - Secondary rank ablation (`r in {4, 16}` at `H=1`) was automatically skipped by the soft elapsed-time guard (`3746.5s >= 3600.0s`) after all primary Gate 1–3 evaluations completed.

---

## 4. Plots

- ![Quotient Parameter R2](plots/quotient_param_r2.png)
- ![Clamped Rollout Curve](plots/clamped_rollout_curve.png)
- ![OOD Detection ROC](plots/ood_roc.png)

---

## 5. Cloud Provenance, Artifacts & Cost Accounting

- **Final Verified Run (`psl-ap-wm-probe-05`):**
  - Instance: `g2-standard-4` (`1x NVIDIA L4`, `STANDARD`, `cos-125-19216-903-17`, `asia-east1-a`, `--network=none` offline container `HF_HUB_OFFLINE=1`), `exit_code = 0`, `elapsed_seconds = 4366` (`72.77 min`, `1.21 GPU-h`).
  - Runner image: `us-central1-docker.pkg.dev/predictive-state-learning/psl-smolwam/ap-wm-data@sha256:8d0e2146f312edbfc0197363e744084ce8137e29681c4f77a5f26dd1df06d0b9`
  - Code tarball: `gs://predictive-state-learning-p1-artifacts/inputs/psl-ap-wm/ap_wm_code_v3.tar.gz#1797623313537489` (SHA-256 `3c3ab411f8f2ac7b269ca650da78f0b338d3b97a4a8646dbc36786a3fd28a305`)
- **GCS Exact-Generation Receipts (`runs/psl-ap-wm-probe-05/`):**
  - `gs://predictive-state-learning-p1-artifacts/runs/psl-ap-wm-probe-05/apwm_bundle.tar.gz#1797627768677555` (`1,495,734 B`, SHA-256 `a7aecf96b6e689994c98203d2152294e5e8caf5e0663204f5a17947be4280d6e`)
  - `gs://predictive-state-learning-p1-artifacts/runs/psl-ap-wm-probe-05/receipt.json#1797627769579307` (`2,207 B`)
  - `gs://predictive-state-learning-p1-artifacts/runs/psl-ap-wm-probe-05/inputs_manifest.json#1797627771157221` (`581 B`, SHA-256 `7b1c9970270c451226a8d7e7c1cf7714e28f6e586f3f395d9417adcfbf88b6fd`)
  - `gs://predictive-state-learning-p1-artifacts/runs/psl-ap-wm-probe-05/ap_wm_results.json#1797627772761181` (`8,699 B`, SHA-256 `9474bdecb1aaa964e41cf8a4f719e6d909ce6833e78d4bf7ac0538140061cd26`)
  - `gs://predictive-state-learning-p1-artifacts/runs/psl-ap-wm-probe-05/baseline_parity.json#1797627773581152` (`560 B`, SHA-256 `66cd6dc2739b1a229c1fd651ecc972c2405efca5c2c29974fac624e51add92bf`)
  - `gs://predictive-state-learning-p1-artifacts/runs/psl-ap-wm-probe-05/test1_quotient.json#1797627774397299` (`1,123 B`, SHA-256 `48425ad8fd2749bf56e658299953f239759bd28fcec8c513386bcbe6db2eef4f`)
  - `gs://predictive-state-learning-p1-artifacts/runs/psl-ap-wm-probe-05/test2_clamping.json#1797627775236728` (`5,894 B`, SHA-256 `328b10fc3ed942393428ce53913687bcf3d7ae9f2749fb5355669f0d82ccebfe`)
  - `gs://predictive-state-learning-p1-artifacts/runs/psl-ap-wm-probe-05/features_cache.npz#1797627777204104` (`1,230,461 B`, SHA-256 `fed8251c1e5cbe443e6a815944723787cffd8e2ae1e524c43247a4bc660716c6`)
  - `gs://predictive-state-learning-p1-artifacts/runs/psl-ap-wm-probe-05/plots/clamped_rollout_curve.png#1797627781710691` (`117,685 B`, SHA-256 `35205b84bbfb82fe5305522e190f8e11ac56d6239e952bbe563c0aa117545764`)
  - `gs://predictive-state-learning-p1-artifacts/runs/psl-ap-wm-probe-05/plots/ood_roc.png#1797627782778721` (`81,001 B`, SHA-256 `10ee5a23241ac2e1dcf5d33f6ab5f9a04c212531d45027346e34701d3d0360f5`)
  - `gs://predictive-state-learning-p1-artifacts/runs/psl-ap-wm-probe-05/plots/quotient_param_r2.png#1797627784660675` (`93,417 B`, SHA-256 `d0125700ca4085b73863b5f5dc05c3fc6a9e635c152d218c3b558aa9e29906ab`)
  - `gs://predictive-state-learning-p1-artifacts/runs/psl-ap-wm-probe-05/runtime.log#1797627778848859` (`1,300 B`, SHA-256 `d41c54267f911ed9d6c500077f1ce78df0601ba75c4cf9f2d14b72b58cc756fb`)
  - `gs://predictive-state-learning-p1-artifacts/runs/psl-ap-wm-probe-05/bootstrap.log#1797627780538415` (`26,365 B`, SHA-256 `3e2041db5eaa87e6368273175fe85b49ee6d38f5b875ace4c9280805b03d5ff3`)
- **Cumulative Compute & Cost (`plan.py cost smolwam-l4`, computed list-rate, zero credits assumed):**
  - `psl-ap-wm-probe-01` (`503s` / `8.38 min`, Python `<3.12` f-string syntax bug): `$0.1459` gross (`$0.1081` subtotal)
  - `psl-ap-wm-probe-02` (`566s` / `9.43 min`, `pyarrow >= 20` vs `numpy==1.26.4`): `$0.1622` gross (`$0.1201` subtotal)
  - `psl-ap-wm-probe-03` (`~39.0 min`, stopped early due to unbatched FP32 Walrus runtime): `$0.6324` gross (`$0.4685` subtotal)
  - `psl-ap-wm-probe-04` (`~18.2 min`, stopped early on `Traj 0` `43.07s` timing projection): `$0.3081` gross (`$0.2282` subtotal)
  - `psl-ap-wm-probe-05` (`4366s` / `72.77 min`, completed `exit=0`): `$1.1838` gross (`$0.8769` subtotal)
  - **Cumulative Total L4 Compute:** `147.78 min` = **`2.463 GPU-hours`** (`<= 3.0 GPU-h` cap), **`$2.40 USD` computed gross** at `1.35x` (`$1.78 USD` subtotal, `<= $3.50 USD` cap; billed invoice separate). Additional Cloud Build (`E2_HIGHCPU_8`) usage across 6 builds (`54700187`, `08bcd33f`, `42100451`, `10093834`, `55ed67dd`, `859dbf08`) totaled ~`22.6 min` actual build execution (~$0.04 list rate / within Cloud Build free daily minutes).
- **Zero-Leak Cleanup:** Deleted `psl-ap-wm-probe-05` (`asia-east1-a`) and `psl-tmp-asia-east1` (`asia-east1`). `python3 research/platforms/gcp/check_readiness.py --strict` returned `"passed": true` with `0` active instances, disks, MIGs, templates, Batch jobs, pending ops, or Workflows, and `psl-p1-vpc` subnets list contains only `psl-p1-iowa`.
