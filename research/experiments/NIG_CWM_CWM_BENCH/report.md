# Step B Frozen Kill-Test Report — NIG-CWM on `galilai-group/counterfactual-WM` (`HandReach`, `DINOv2-S`)

- **Date:** 2026-12-18
- **Branch / Draft PR:** `research/nig-cwm-kill-test` · [Draft PR #19](https://github.com/richardcheam/predictive-state-learning/pull/19) (pre-Step-B head `5f15f30d71a59dc4abf81e894ecd692d4c901653`, unanchored report commit `679a5437ee716f1d400e578ee17965468735347f`)
- **Upstream Benchmark Pin:** `galilai-group/counterfactual-WM @ 5c84bba92b2ff19d41175070a61238fa1396d10d` (`MIT`), frozen `DINOv2-S` CLS encoder (`dinov2s_cls`, snapshot `4610ca143709d58a633b6397a74412c2c3842454/model.safetensors`, `384`-d raw features, zero ZCA whitening)
- **Container Image:** `us-central1-docker.pkg.dev/predictive-state-learning/psl-smolwam/nig-cwm-cwmbench@sha256:c67c854f6b7928619558e5316c2d2c018f1fde1fde75730ac4d9fb43e0f59bba` (`stepb-v1`)
- **Staged Code Bundle (`stepb-04`, Final Repaired):** `gs://predictive-state-learning-p1-artifacts/inputs/psl-nig-cwm-stepb/nig_cwm_stepb_v3.tar.gz#1797610929756355` (`96,407` B, SHA-256 `9fe7f6ddd05ac591920ec16680ded65e2fa7887ee11ecdf8a75e94f93d0ec6db`)
- **Artifacts (`stepb-04`):** [preflight.json](preflight.json) · [gate0_summary.json](gate0_summary.json) · [step_b_results.json](step_b_results.json) · [preflight_parity.png](plots/preflight_parity.png) · [gate0_headroom.png](plots/gate0_headroom.png)
- **Final Verdict:** **`GATE0_NO_HEADROOM_CWM_BENCH` (`NIG-CWM` Retired on `CWM_BENCH`)** — After repairing the unanchored counterfactual prediction bug via uniform `residual_transport` / `readout_transport` (`apply_residual_transport`, `apply_readout_transport`) and scaling `BlindFactualPredictor` to a 2-block width-1024 pre-LN residual MLP on `4,000` unlabeled episodes (`T = 6`, `8,000` steps), `stepb-04` passed `HandReach` Preflight parity cleanly (`readout_held_r2 = 0.9885`, `lam = 0.0` `CWM 95.39%` vs `Blind 20.73%`, `lam = 1.0` `CWM 11.31%` vs `Blind 44.87%`). At **Gate 0 (`Regime 2 = r2a_lam1 + r2b_sat`, `k in {1, 3, 5}`)**, anchored privileged `Oracle` (`zero_init_max_diff = 0.0`) rose from `48.88% -> 66.90%` on pure multiplicative `r2a_lam1`, yet scored `10.11%` on nonlinear saturation `r2b_sat`, yielding **`38.50%`** combined physical `R²` vs `Blind 23.77%` (`+14.74 pp`) and `CWM -37.12%`—still short of the locked **`+25.0 pp`** Gate 0 headroom bar. Per the frozen finality rule, execution stopped permanently at Gate 0 (`exit_code = 0`) without post-hoc tuning, and `NIG-CWM` is retired on `CWM_BENCH`.

---

## 1. Preflight Parity Verification (`HandReach`, `DINOv2-S` Raw Features)

1. **Upstream Simulator Determinism (`pytest -m sim tests/test_sims.py -k "hand or cup"`):** **`5 passed, 5 deselected in 9.34s`** (`sim_pytest_exact_sha256 = true`, `sim_epsilon_sha256_match = true`).
2. **Offline Weight Verification (inside container):** Loaded `timm/vit_small_patch14_dinov2.lvd142m` snapshot `4610ca143709d58a633b6397a74412c2c3842454/model.safetensors` under `HF_HUB_OFFLINE=1` and `--network=none` with `MUJOCO_GL=egl`.
3. **Counterfactual Dial Reproduction (`k = 1`, `n_parents = 48`, `n_draws = 4`, `n_queries = 4`):**

| Preflight Metric (`hand`) | `stepb-03` (900 eps, width-512) | **`stepb-04` (4,000 eps, 2-block width-1024)** | Locked Threshold | Status |
|---|---|---|---|---|
| Frozen `PhysicalReadoutHead` held-out `R²` | `0.9866` | **`0.9885`** (`98.85%`) | `>= 0.90` | **PASS** |
| Nominal `BlindFactualPredictor` val norm. MSE | `0.6104` (`disp=0.7671`) | **`0.4970`** (`disp=0.7659`) | Logged | — |
| `lambda = 0.0` (Additive): `Blind` / `CWM` `R²` | `19.22%` / `91.44%` | `20.73%` / **`95.39%`** (`+74.66 pp`) | `CWM >= Blind + 15 pp` and `>= 65%` | **PASS** |
| `lambda = 1.0` (Mult.): `Blind` / `CWM` `R²` | `37.41%` / `-2.73%` | `44.87%` / **`11.31%`** (`-33.56 pp`) | `CWM <= 20%` and `< Blind` | **PASS** |

![Step B Preflight Parity (stepb-04)](plots/preflight_parity.png)

---

## 2. Gate 0 — Anchored Privileged Oracle Headroom Check (`HandReach` `Regime 2`, `k in {1, 3, 5}`)

- **Repair Applied (`stepb-03 -> stepb-04`):** Applied uniform CWM counterfactual anchoring (`residual_transport`: `z_obs_next + g(z_t, a', u) - g(z_t, a_fact, u)`; `readout_transport`: `pi(z_obs_next) + pi(g(z_t, a', u)) - pi(g(z_t, a_fact, u))`) to `Oracle` (and identically for `ALPaCA`, `LeMémoire`, `NIG-CWM` + Retry planning), upgraded `BlindFactualPredictor` to a 2-block width-1024 pre-LN residual MLP (`8,000` steps), and scaled factual training data to `4,000` persistent episodes (`T = 6` -> `24,000` transitions). Verified locally that at zero initialization (`u_hat = 0`), anchored `Oracle` and anchored `NIG-CWM` equal `apply_*_transport` on `f_nom` (`max_diff = 0.0`) and Additive `CWM` (`max_diff < 1e-5`).
- **Result on `Regime 2` (`r2a_lam1` + `r2b_sat` averaged across online filter steps `k in {1, 3, 5}`, each scoring 1-step counterfactuals from the shared undisturbed branch anchor):**

| Run / Config | `Blind` (`f_nom`) | `CWM` | `Oracle` `r2a_lam1` | `Oracle` `r2b_sat` | `Oracle` Mean (`R2`) | Oracle vs `max(Blind, CWM)` | Locked Bar | Verdict |
|---|---|---|---|---|---|---|---|---|
| `stepb-03` (unanchored, `900` eps) | `20.91%` | `-44.88%` | `48.88%` | `20.25%` | `34.56%` | `+13.65 pp` | `>= +25.0 pp` | **FAIL** |
| **`stepb-04` (anchored, `4,000` eps)** | **`23.77%`** | **`-37.12%`** | **`66.90%`** | **`10.11%`** | **`38.50%`** | **`+14.74 pp`** | `>= +25.0 pp` | **FAIL (`GATE0_NO_HEADROOM_CWM_BENCH`)** |

![Step B Gate 0 Headroom (stepb-04)](plots/gate0_headroom.png)

---

## 3. Gates 1–3 Summary & Directly Observed Failure Analysis

| Gate | Requirement | Status (`step_b_results.json`) |
|---|---|---|
| Preflight (`HandReach`, `DINOv2-S`) | `test_sims` + `R² >= 0.90` + `lam=0` CWM pass + `lam=1` CWM collapse | **PASS** (`98.85%`, `+74.66 pp` at `lam=0`, `-33.56 pp` at `lam=1`) |
| **Gate 0 (`HandReach` Oracle headroom)** | `Oracle >= max(Blind, CWM) + 25 pp` on `R2` | **FAIL (`+14.74 pp < +25.0 pp`) -> `GATE0_NO_HEADROOM_CWM_BENCH`** |
| Preflight & Gate 0 (`Ball-in-Cup`) | — | Not executed (permanently halted on `HandReach` Gate 0 stop) |
| Baseline Sanity & Gates 1–3 | `ALPaCA`, `LeMémoire`, `NIG-CWM` (`F1/F2`, `CF R²`, Same-Event Retry) | Not executed (halted at Gate 0; `NIG-CWM` retired on `CWM_BENCH`) |

### Directly Observed Findings (No Post-Hoc Tuning)
1. **Anchoring + Data Scaling Worked on Pure Multiplicative Shifts (`r2a_lam1`: `48.88% -> 66.90%`, `+18.02 pp`), Confirming the `stepb-03` Diagnosis:** Canceling static `DINOv2-S` visual state error via `readout_transport` raised pure multiplicative `Oracle` `R²` cleanly to `66.90%` (`+43.13 pp` over `Blind`), proving the anchoring fix behaved as expected on `r2a_lam1`.
2. **Nonlinear Saturation `r2b_sat` (`10.11%`) Destroyed Combined Headroom:** Even privileged `Oracle` conditioned on `[eps, lam, is_sat]` (`zero_init_max_diff = 0.0`) scored only `10.11%` on `r2b_sat`, where `apply_command_disturbance` applied a boosted pre-saturation drive (`1.35 * driver`) inside `1.2 * tanh(pre / 1.2)` over a frozen 1-step `f_nom` (`384`-d CLS, `20`-d action) trained on mixed episodes (`10%` nominal, `90%` `6`-way `lam × sat` split -> ~`600` eps per corner). Averaged across `r2a_lam1` (`66.90%`) and `r2b_sat` (`10.11%`), `Oracle` reached `38.50%` (`+14.74 pp` above `Blind 23.77%`), missing the locked `+25.0 pp` Gate 0 threshold cleanly.
3. **Prior Operational Incidents (`stepb-01` & `stepb-02`):** Retained identically (`stepb-01`: COS `--gpus all` CDI `exit 125` + GCS list `403` + idle `~96 min`; `stepb-02`: pre-anchor warm-up disturbance leak failing preflight).

---

## 4. GCS Artifacts, SHA-256 Receipts & Cumulative Gross Spend Ledger

### Recovered GCS Objects (`gs://predictive-state-learning-p1-artifacts/runs/psl-nig-cwm-stepb-04/`)
Every SHA-256 checksum below was independently verified locally against `receipt.json` (`sha256 = 0951e7a4769fa3b781e2c129a7f49936485ec1647b299bf7538289f543d2137b`):

| GCS Object (Exact `#generation`) | Bytes | SHA-256 |
|---|---|---|
| `step_b_results.json#1797612525644296` | `1,747` | `678039dd5a205aeba22114ee14d18d2cab4d9423d0d723f031b40bed45fe89a5` |
| `gate0_summary.json#1797612523994597` | `317` | `ba1080fb3dffad4b13824c2d9357b298b09a65d83a1572d480c243aaf9dcd717` |
| `preflight.json#1797612523164065` | `324` | `308dd11d63f245d52b053f701c53ff2b08c6463a62320cf762c15422572ccc49` |
| `receipt.json#1797612522329746` | `1,648` | `0951e7a4769fa3b781e2c129a7f49936485ec1647b299bf7538289f543d2137b` |
| `stepb_bundle.tar.gz#1797612521476090` | `82,643` | `5cc4e9430864abd78e1723a86a7078a4daad72188012a4c39e9d18a24f173822` |
| `runtime.log#1797612526445071` | `4,028` | `a7007a34c7d315674b2848c23acbf417361a4378e9432aba198232a3367751fd` |
| `bootstrap.log#1797612528070031` | `28,946` | `0de674ba1c2e065b87853d9b3899522507cb8b283de979ce364897b93b1db024` |
| `plots/preflight_parity.png#1797612530635411` | `47,820` | `5bfde513e56161f71e0486ade93c3a1a726a9b271c9376fe3afb65ba5bb8a44b` |
| `plots/gate0_headroom.png#1797612528931999` | `39,088` | `d451f8520aa1fd4bd498716976514c23948c09627727f4b76944c8a53f119898` |

*(Prior `stepb-03` receipt remains preserved at `gs://predictive-state-learning-p1-artifacts/runs/psl-nig-cwm-stepb-03/receipt.json#1797609148349442`.)*

### Cumulative Step B Compute Usage, Gross Cost & Zero-Leak Readiness
- **Regional Allocation Note (`stepb-04`):** `us-central1-{a,b,c}` returned `ZONE_RESOURCE_POOL_EXHAUSTED` for `g2-standard-4`; allocated in `asia-east1-a` (`16:23:25Z -> 16:49:50Z`).
- **Cumulative Step B VM+Disk List-Rate Gross Estimate (`plan.py cost smolwam-l4`, 1.35× overhead, zero credits):**
  - `psl-nig-cwm-stepb-01` (`northamerica-northeast2-a`, `96 min` = `1.60 GPU-h`): **`$1.5568`** computed (`us-central1` rate)
  - `psl-nig-cwm-stepb-02` (`asia-east1-a`, `22 min` = `0.37 GPU-h`): **`$0.3568`** computed (`us-central1` rate)
  - `psl-nig-cwm-stepb-03` (`asia-east1-a`, `17 min` = `0.28 GPU-h`): **`$0.2757`** computed (`us-central1` rate)
  - `psl-nig-cwm-stepb-04` (`asia-east1-a`, `27 min` = `0.45 GPU-h`, script `1,498 s`, `run_step_b` `1,159.8 s`): **`$0.4378`** computed (`us-central1` rate)
  - **Total Step B (`stepb-01..04`):** **`162 min` (`2.70 GPU-h` vs `<= 10.0` cap), `$2.6271` computed `us-central1` list-rate VM+disk gross** (remaining balance `~7.30 GPU-h` / `~$7.37` against the `$10.00` Step B / `$30.00` Stage 1 authorization; excludes small regional price delta, cross-region AR pulls, and `~20.8 min` Cloud Build `e2-highcpu-8` image build across `2bd76b8c`, `cf3e7bc2`, `49412852`, pending Cloud Billing reconciliation).
- **Zero-Leak Teardown:** Deleted `psl-nig-cwm-stepb-04` and `psl-tmp-asia-east1` at `2026-12-18T16:49:50Z`; `python3 research/platforms/gcp/check_readiness.py --strict` returned **`"passed": true`** (`0` instances, `0` disks, `0` MIGs, `0` templates, `0` Batch jobs, `0` pending Compute ops, `0` Workflows) and `psl-p1-vpc` subnets list confirmed only `psl-p1-iowa` (`us-central1`, `10.60.0.0/28`).
