# Step B Frozen Kill-Test Report — NIG-CWM on `galilai-group/counterfactual-WM` (`HandReach`, `DINOv2-S`)

- **Date:** 2026-12-18
- **Branch / Draft PR:** `research/nig-cwm-kill-test` · [Draft PR #19](https://github.com/richardcheam/predictive-state-learning/pull/19) (base before Step B: `5f15f30d71a59dc4abf81e894ecd692d4c901653`)
- **Upstream Benchmark Pin:** `galilai-group/counterfactual-WM @ 5c84bba92b2ff19d41175070a61238fa1396d10d` (`MIT`), frozen `DINOv2-S` CLS encoder (`dinov2s_cls`, snapshot `4610ca143709d58a633b6397a74412c2c3842454/model.safetensors`, `384`-d raw features, zero ZCA whitening)
- **Container Image:** `us-central1-docker.pkg.dev/predictive-state-learning/psl-smolwam/nig-cwm-cwmbench@sha256:c67c854f6b7928619558e5316c2d2c018f1fde1fde75730ac4d9fb43e0f59bba` (`stepb-v1`)
- **Staged Code Bundle (`stepb-03`):** `gs://predictive-state-learning-p1-artifacts/inputs/psl-nig-cwm-stepb/nig_cwm_stepb_v2.tar.gz#1797608178489471` (`95,755` B, SHA-256 `e87a7fcc1bc82bbf32f7ca98d694b2c366d23c163e3b70acea399b8d7bae1cde`)
- **Artifacts:** [preflight.json](preflight.json) · [gate0_summary.json](gate0_summary.json) · [step_b_results.json](step_b_results.json) · [preflight_parity.png](plots/preflight_parity.png) · [gate0_headroom.png](plots/gate0_headroom.png)
- **Final Verdict:** **`GATE0_NO_HEADROOM_CWM_BENCH`** — Preflight parity on `HandReach` (`DINOv2-S`, raw `384`-d features) passed cleanly (`readout_held_r2 = 0.9866`, `lam0`: `CWM 91.44%` vs `Blind 19.22%`, `lam1`: `CWM -2.73%` vs `Blind 37.41%`). However, at **Gate 0 (`Regime 2 = r2a_lam1 + r2b_sat`)**, privileged `Oracle` (`oracle_zero_init_max_diff = 0.0`) scored `34.56%` mean physical counterfactual `R²` (`48.88%` on `r2a_lam1`, `20.25%` on `r2b_sat`) vs `Blind 20.91%` and `CWM -44.88%`, yielding `+13.65 pp` over `max(Blind, CWM)`—below the locked `+25.0 pp` Gate 0 headroom threshold. Execution stopped cleanly (`exit_code = 0`) on `HandReach` before `Ball-in-Cup` (`cup`) and Gates 1–3 (`ALPaCA-JEPA`, `LeMémoire`, `NIG-CWM`) without post-hoc tuning.

---

## 1. Preflight Parity Verification (`HandReach`, `DINOv2-S` Raw Features)

1. **Upstream Simulator Determinism (`pytest -m sim tests/test_sims.py -k "hand or cup"`):** **`5 passed, 5 deselected in 9.49s`** (`sim_pytest_exact_sha256 = true`, `sim_epsilon_sha256_match = true`).
2. **Offline Weight Verification (inside container):** Loaded `timm/vit_small_patch14_dinov2.lvd142m` snapshot `4610ca143709d58a633b6397a74412c2c3842454/model.safetensors` under `HF_HUB_OFFLINE=1` and `--network=none` with `MUJOCO_GL=egl`.
3. **Counterfactual Dial Reproduction (`k = 1`, `n_parents = 48`, `n_draws = 4`, `n_queries = 4`):**

| Preflight Metric (`hand`) | Observed | Locked Threshold | Status |
|---|---|---|---|
| Frozen `PhysicalReadoutHead` held-out `R²` | **`0.9866`** (`98.66%`) | `>= 0.90` | **PASS** |
| Nominal `BlindFactualPredictor` val normalized MSE | `0.6104` (`disp_scale = 0.7671`) | Logged | — |
| `lambda = 0.0` (Additive bias): `Blind` / `CWM` `R²` | `19.22%` / **`91.44%`** (`+72.22 pp`) | `CWM >= Blind + 15 pp` and `>= 65%` | **PASS** |
| `lambda = 1.0` (Multiplicative gain fault): `Blind` / `CWM` `R²` | `37.41%` / **`-2.73%`** (`-40.14 pp`) | `CWM <= 20%` and `< Blind` | **PASS** |

![Step B Preflight Parity](plots/preflight_parity.png)

---

## 2. Gate 0 — Privileged Oracle Headroom Check (`HandReach` `Regime 2`, `k in {1, 3, 5}`)

- **Setup:** `BlindFactualPredictor` (`f_nom`) and `PhysicalReadoutHead` (`pi`) trained strictly on `900` unlabeled persistent-episode rollouts (`T = 10`, mixture of `none` 10% and `affine` `lam in {0.0, 0.5, 1.0}` × `saturate in {False, True}`). `OracleCWMAdapter` (`hidden_dim = 386`, parameter-matched, conditioned on `c_true = [eps, lam, is_sat]`, `zero_init_max_diff = 0.0`) trained identically on 1-step prediction residuals (`epochs_adapt = 24`, early stopped on 10% validation split) with frozen `f_nom` and `DINOv2-S`.
- **Result:** On `Regime 2` (`r2a_lam1` + `r2b_sat` averaged across `k in {1, 3, 5}`):

| Regime / Metric (`hand`) | `Blind` (`f_nom`) | `CWM` (`cwm/counterfactual.py`) | `Oracle` (`f_nom + Delta(c_true)`) | Oracle vs `max(Blind, CWM)` | Locked Gate 0 Bar | Verdict |
|---|---|---|---|---|---|---|
| `r2a_lam1` (`lam = 1.0` multiplicative) | — | — | `48.88%` (`0.4888`) | — | — | — |
| `r2b_sat` (`lam = 1.0` + `1.2*tanh` saturation) | — | — | `20.25%` (`0.2025`) | — | — | — |
| **Combined `Regime 2` mean `R²`** | **`20.91%`** (`0.2091`) | **`-44.88%`** (`-0.4488`) | **`34.56%`** (`0.3456`) | **`+13.65 pp`** (`+0.1365`) | **`>= +25.0 pp`** | **FAIL** |

![Step B Gate 0 Headroom](plots/gate0_headroom.png)

---

## 3. Gates 1–3 Summary & Directly Observed Failure Analysis

| Gate | Requirement | Status (`step_b_results.json`) |
|---|---|---|
| Preflight (`HandReach`, `DINOv2-S`) | `test_sims` + `R² >= 0.90` + `lam=0` CWM pass + `lam=1` CWM collapse | **PASS** (`98.66%`, `+72.22 pp` at `lam=0`, `-40.14 pp` at `lam=1`) |
| **Gate 0 (`HandReach` Oracle headroom)** | `Oracle >= max(Blind, CWM) + 25 pp` on `R2` | **FAIL (`+13.65 pp < +25.0 pp`) -> `GATE0_NO_HEADROOM_CWM_BENCH`** |
| Preflight & Gate 0 (`Ball-in-Cup`) | — | Not executed (halted on `HandReach` Gate 0 fail-fast break) |
| Baseline Sanity & Gates 1–3 | `ALPaCA`, `LeMémoire`, `NIG-CWM` (`F1/F2`, `CF R²`, Same-Event Retry) | Not executed (halted at Gate 0) |

### Directly Observed Failure & Harness Notes
1. **Why Oracle Missed `+25 pp` on Frozen `HandReach` `Regime 2` (`48.88%` on `r2a_lam1`, `20.25%` on `r2b_sat`):**
   - `OracleCWMAdapter` predicted a zero-initialized additive delta on top of a frozen 1-step `BlindFactualPredictor` (`f_nom` normalized val MSE `0.6104`, `disp_scale = 0.7671`) in raw 384-D `DINOv2-S` CLS space across a 20-D action space, trained on `900` trajectories sampled across `7` disturbance configurations (leaving limited examples per extreme `(lam=1.0, sat=True)` regime).
   - `r2b_sat` proved substantially harder (`20.25%`) than linear `r2a_lam1` (`48.88%`), pulling the combined `Oracle` average down to `34.56%` (`+13.65 pp` above `Blind 20.91%`). Under the frozen Gate 0 stop rule, neither architecture changes, `f_nom` co-adaptation, nor post-hoc hyperparameter tuning were applied.
2. **Resolved Engineering Incidents (`stepb-01` & `stepb-02`, Logged Faithfully):**
   - **`psl-nig-cwm-stepb-01` (`northamerica-northeast2-a`):** Container exited immediately (`exit 125`) because COS CDI requires `--runtime=nvidia -e NVIDIA_VISIBLE_DEVICES=nvidia.com/gpu=all` rather than `--gpus all`, GCS `gcloud storage cp` failed `403` on missing `storage.objects.list` (`psl-worker` least privilege), and missing `poweroff` left the VM idle for `~96 min`. Deleted at `2026-12-18T15:10:20Z`.
   - **`psl-nig-cwm-stepb-02` (`asia-east1-a`):** Container ran GPU+EGL cleanly (`EXIT_CODE = 1`), failed `HandReach` preflight (`lam0_blind_r2 = 85.24%`) because the 2 warm-up steps ran under `ev_base` (leaking disturbance into the parent anchor state `z_0`, fixed in `v2` to share an undisturbed parent anchor matching `cwm/sims/population.py`), hit `KeyError: 'gate0'` in `_save_step_b_plots`, and wrote an empty `receipt.json` due to stdin heredoc redirection. Deleted at `2026-12-18T15:35:18Z`.

---

## 4. GCS Artifacts, SHA-256 Receipts & Gross Spend Ledger

### Recovered GCS Objects (`gs://predictive-state-learning-p1-artifacts/runs/psl-nig-cwm-stepb-03/`)
Every SHA-256 checksum below was independently verified locally against `receipt.json` (`sha256 = ec8299da2d1dcb8186633c0c9e0b998876446b481058771daf843e2091e857f3`):

| GCS Object (Exact `#generation`) | Bytes | SHA-256 |
|---|---|---|
| `step_b_results.json#1797609150841228` | `1,750` | `4233aca47d13f86ec1b9be2bf6312fb48536fb1158a16d96904dd5422f2c1195` |
| `gate0_summary.json#1797609150020342` | `319` | `2d663e87f225d2b54e7f574ea7e0ee984dd58465aa518e1eaae68ead8cea46f3` |
| `preflight.json#1797609149184615` | `325` | `6e844a54f015111cf606d6ac3d30687debdec2d0daf04ad1837ef149f5e806e0` |
| `receipt.json#1797609148349442` | `1,647` | `ec8299da2d1dcb8186633c0c9e0b998876446b481058771daf843e2091e857f3` |
| `stepb_bundle.tar.gz#1797609146867707` | `82,955` | `b81d5e8e63705eeced816c9080aa6fbe79be7c83b0ca2e8441c963661724c7e9` |
| `runtime.log#1797609151705409` | `3,930` | `7527740d864018900fcfcbc71c3ed494764ff25109db03bbc816e562b7d42f9f` |
| `bootstrap.log#1797609153324334` | `28,787` | `d2b6680d967b3925606a8fc0f5a4d8381047f743ae91e3fca89689dd31420b62` |
| `plots/preflight_parity.png#1797609155043928` | `47,527` | `92d4620ba500ede6674ed72ee0cfb8976ea1c9c058d52b12519a44483198ae19` |
| `plots/gate0_headroom.png#1797609154175943` | `39,569` | `75641138bab6179a43672facd9dd25c3d890f749ceb2d028da2ac9d2cd68862b` |

### Compute Usage, Cost & Zero-Leak Readiness
- **Regional Capacity Notes:** Standard L4 allocation timed/stocked out (`ZONE_RESOURCE_POOL_EXHAUSTED`) across `us-central1`, `us-east1`, `us-west1`, `us-east4`, `us-west4`, `northamerica-northeast1`, `europe-west1`, `europe-west4` (`g2-standard-4`, `g2-standard-8`, and `n1-standard-4+T4` in `us-central1`), and subsequently `northamerica-northeast2`, `europe-west2`, `europe-west3`, and `europe-west6`, succeeding in `northamerica-northeast2-a` (`stepb-01`) and `asia-east1-a` (`stepb-02`, `stepb-03`).
- **Cumulative Step B GPU-Hours & List-Rate Gross Estimate (`plan.py cost smolwam-l4`, 1.35× overhead, zero credits):**
  - `psl-nig-cwm-stepb-01` (`northamerica-northeast2-a`, `96 min` = `1.60 GPU-h`): **`$1.5568`** computed (`us-central1` rate)
  - `psl-nig-cwm-stepb-02` (`asia-east1-a`, `22 min` = `0.37 GPU-h`): **`$0.3568`** computed (`us-central1` rate)
  - `psl-nig-cwm-stepb-03` (`asia-east1-a`, `17 min` = `0.28 GPU-h`, script elapsed `922 s`, `run_step_b` `590.3 s`): **`$0.2757`** computed (`us-central1` rate)
  - **Total Step B VM+disk:** **`135 min` (`2.25 GPU-h` / `<= 10.0` cap), `$2.1893` computed `us-central1` list-rate gross** (excluding small regional price delta, cross-region `us-central1 -> northamerica-northeast2` / `asia-east1` AR image pulls, and ~`20.8 min` Cloud Build `e2-highcpu-8` image build across `2bd76b8c`, `cf3e7bc2`, `49412852`; exact GCP billing remains pending Cloud Billing reconciliation, well inside the `$10.00` Step B / `$30.00` Stage 1 authorization).
- **Zero-Leak Teardown:** Deleted `psl-nig-cwm-stepb-03` and `psl-tmp-asia-east1` at `2026-12-18T15:53:23Z`; `python3 research/platforms/gcp/check_readiness.py --strict` returned **`"passed": true`** (`0` instances, `0` disks, `0` MIGs, `0` templates, `0` Batch jobs, `0` pending Compute ops, `0` Workflows) and `psl-p1-vpc` subnets list confirmed only `psl-p1-iowa` (`us-central1`, `10.60.0.0/28`).
