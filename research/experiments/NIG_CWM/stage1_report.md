# NIG-CWM Stage 1 Kill-Test Report (Frozen LeWM PushT)

- **Date:** 2026-12-17
- **Branch / Draft PR:** `research/nig-cwm-kill-test` · [Draft PR #19](https://github.com/richardcheam/predictive-state-learning/pull/19) (base `research/contactworld-system-readiness` @ `c5303a668ebfaef40fc0a40a4a125d265c48c50a`)
- **Pinned Runner Bundle (`run-06`):** `gs://predictive-state-learning-p1-artifacts/inputs/psl-nig-cwm-stage1/nig_cwm_code_v4.tar.gz#1797540989719308` (`33,593` B, SHA-256 `32454d62c85bf5a911c5cb49ca05614675cab3db25e254d170b3dc7f486ef073`)
- **Raw Result Artifacts:** [preflight_diagnostics.json](preflight_diagnostics.json) · [gate0_summary.json](gate0_summary.json) · [stage1_results.json](stage1_results.json)
- **Verdict:** **`GATE0_STOP`** — Stopped at pre-registered Gate 0 (`passed: false`). Nominal preflight parity succeeded (`100%` GT replay, `100%` official `RH=5` CEM, `0.0293` 1-step whitened MSE), but the privileged Gate 0 Oracle failed to clear the required headroom bar over frozen `Nominal` (`oracle_cf_mse = 3.542` vs `nominal_cf_mse = 2.237`; `oracle_cl_success = 0.01` vs `0.0`). Per the frozen kill-test protocol, Gates 1–3 (`NIG-CWM`, `ALPaCA-JEPA`, `LeMémoire`) were **not** executed and no hyperparameters were tuned post-hoc.

---

## 1. Pinned Cloud Artifacts & SHA-256 Receipts (`psl-nig-cwm-stage1-06`)

| Role | GCS URI / Image Digest | Exact Bytes | SHA-256 |
|---|---|---|---|
| Container image | `us-central1-docker.pkg.dev/predictive-state-learning/psl-smolwam/nig-cwm@sha256:005e3cef...` | Immutable digest | `005e3cef00fe1273950d6f2e378c9ffb2626e8557609b97a212f0f658e93d60b` |
| Frozen `LeWM` weights | `.../inputs/psl-nig-cwm-stage1/weights.pt#1797528680935186` | `72,290,721` | `48938400ae3464c9680731287f583a9cb516f55a8ec64ea13a91be47fb15b607` |
| `LeWM` config | `.../inputs/psl-nig-cwm-stage1/config.json#1797528678106635` | `1,313` | `2564086e961e7b5c7c04dffc451091115b389a590645ff19653c64fd0bc16e09` |
| PushT expert H5 (`.zst`) | `.../inputs/psl-nig-cwm-stage1/pusht_expert_train.h5.zst#1797529382135311` | `13,136,247,974` | `7cfbd6d90fa2f27876379a5ff169715a36ed82edbda64f9e5b5bfa34d212f318` |
| Stage 1 code bundle (`v4`) | `.../inputs/psl-nig-cwm-stage1/nig_cwm_code_v4.tar.gz#1797540989719308` | `33,593` | `32454d62c85bf5a911c5cb49ca05614675cab3db25e254d170b3dc7f486ef073` |
| `run-06` `receipt.json` | `.../runs/psl-nig-cwm-stage1-06/receipt.json#1797545885239757` | `1,398` | Verified on download |
| `run-06` `preflight_diagnostics.json` | `.../runs/psl-nig-cwm-stage1-06/preflight_diagnostics.json#1797545885929566` | `1,465` | `4a3bf89236e859f1eae31cc1e8670a77fb3349d8739854c520f70a8c0b861ac8` |
| `run-06` `gate0_summary.json` | `.../runs/psl-nig-cwm-stage1-06/gate0_summary.json#1797545886611084` | `460` | `03bd5d9b354ca1dff936253137c4e0e3ab5fee0815747b8d77b92e4e9d458e3b` |
| `run-06` `stage1_results.json` | `.../runs/psl-nig-cwm-stage1-06/stage1_results.json#1797545887298752` | `2,149` | `ea7c49739e62665942d1c31e9920cecee0a8af33ff90dbf539c181c460ddab8e` |
| `run-06` `runtime.log` | `.../runs/psl-nig-cwm-stage1-06/runtime.log#1797545887976363` | `2,842` | `b3690418b7392fd6ed17e9ca17bacda2fe8febbec0250a7533abb09656f34a91` |
| `run-06` `stage1_bundle.tar.gz` | `.../runs/psl-nig-cwm-stage1-06/stage1_bundle.tar.gz#1797545884555898` | `1,872` | `dfb3bfb9a1a5055dc7e23e3cd6cab030fc20c532d270479e34cceb0ba0b8b3a0` |

GCS prefix root: `gs://predictive-state-learning-p1-artifacts/` (HF source pins: `quentinll/lewm-pusht` model @ `22b330c2` & dataset @ `655cd446`; `HazelNam/anygoal` @ `b27f9dac`, `anygoal_manifest.json#1797528677591146`).

---

## 2. Preflight Nominal Verification (`run-06`, Validating Diagnostics)

Before testing shifted regimes, two engineering bugs surfaced in `run-03` and `run-05` were fixed cleanly in `whitening.py`, `cem_planner.py`, and `pusht_shifted.py`:
1. **ZCA Eigenvalue Explosion (`eps_w = 1e-5` -> `relative_eps = 0.05`):** Nominal 192-D `LeWM` BatchNorm embeddings (`N = 2,735` frames) have a heavily skewed covariance spectrum (`min = 1.03e-5`, `median = 5.67e-4`, `mean = 0.815`, `max = 35.55`). Using `eps_w = 1e-5` inverted near-null dimensions by `~100x` (`nominal_h5_1step_wmse = 10.470` in `run-03`); switching to `eff_eps = 0.05 * mean = 0.04073` reduced `nominal_h5_1step_wmse` **357x** to **`0.02931`** (`5step = 0.1089`).
2. **Nominal Friction & Official `RH=5` CEM Alignment (`block_friction = 0.0`, `with_target = True`):** `run-05` caught a discrepancy where `PhysicsConfig.block_friction` defaulted to `1.0` instead of Pymunk's native `0.0`, causing closed-loop CEM `0%` (`PREFLIGHT_FAIL` at `719.8s`). Setting nominal `block_friction = 0.0`, matching `with_target = True`, and optimizing in standardized `N(0, 1)` action space under raw `LeWM.criterion` MSE restored full nominal fidelity:

| Preflight Check (`run-06`) | Observed Result | Notes |
|---|---|---|
| Render parity (`with_target=True` vs `False`) | **`True`** (`L1 = 0.502` vs `2.332` on `[0,255]`) | Embedding MSE: init `0.00193`, goal `0.00089` |
| H5 GT action replay (`5` blocks) | **`100%` (`1.0`)** | Mean pos err `2.61e-5 px`, angle err `0.0 rad` |
| Open-loop frozen `P_0` MSE (Sim `1` / `5`-step raw) | **`0.00255` / `0.00614`** | H5 raw: `0.00201` / `0.01182`; whitened: `0.0293` / `0.1089` |
| Nominal CEM on H5 replay (`receding_horizon=5`, `10` blocks) | **`100%` (`1.0`)** | Mean final pos err `9.32 px`, CEM cost `55.14 -> 0.785` |
| Nominal CEM (`receding_horizon=2`, `20` blocks, warm-start) | `0.0%` (`0.0` on both H5 & Sim starts) | Warm-start / long-horizon rollout breaks closed-loop nominal MPC (see Sec. 3) |

![Preflight Nominal Parity](plots/preflight_parity.png)

---

## 3. Gate 0 — Oracle Headroom Check (`run-06`, Verdict: `GATE0_STOP`)

Protocol Gate 0 rule: Oracle (conditioned on the 9-D ground-truth physics vector `c_true`) must beat **both** unadapted `Nominal LeWM` and `CWM` by `>= +15 pp` closed-loop success OR `>= 30%` counterfactual latent MSE reduction across Regimes 1 & 2 (paired seeds, `50` episodes per regime = `100` paired episodes total).

| Metric (Regimes 1 + 2 Combined, `n=100` paired eps) | `Nominal LeWM` (`P_0`) | `CWM` (Additive) | `Oracle` (`c_true`) | Oracle Gain vs Nom / CWM | Gate 0 Bar | Verdict |
|---|---|---|---|---|---|---|
| Closed-loop success (`RH=2`, `20` blocks) | `0.00` (`0.0%`) | `0.00` (`0.0%`) | `0.01` (`1.0%`) | `+1.0 pp` / `+1.0 pp` | `>= +15.0 pp` vs both | **FAIL** |
| Paired counterfactual whitened MSE (`R1+R2`) | **`2.237`** | `5.425` | `3.542` | **`-58.3%`** (worse) / `+34.7%` | `>= +30.0%` vs both | **FAIL** |
| Gate 0 combined headroom verdict | — | — | — | Stopped before Gates 1–3 | Either CL or CF bar | **`GATE0_STOP`** |

- Oracle training converged in-distribution (`train_init_loss = 3.7620 -> train_final_loss = 1.6353`, `600` multi-world episodes, `60` epochs), yet **did not generalize out-of-sample** to held-out paired counterfactuals (`3.542` vs unadapted `Nominal` `2.237`, `+58.3%` higher error). Meanwhile `CWM` additive transfer doubled error (`5.425`) due to contact/free-space switching.
- **Observed methodological reasons for Gate 0 absence of headroom:**
  1. **Closed-loop `RH=2` warm-start degradation (`100%` at `RH=5` -> `0%` at `RH=2`):** Even on nominal PushT with `0.0` friction and `0.0026` 1-step `P_0` MSE, switching from the official `LeWM` `pusht.yaml` setting (`receding_horizon=5, n_blocks=10`) to warm-started `receding_horizon=2, n_blocks=20` collapsed closed-loop CEM success from `100%` to `0%` before any physics shift occurred. Because `Nominal` and `Oracle` both suffer this closed-loop `RH=2` collapse, Gate 0 closed-loop success stayed near `0%` across all arms.
  2. **Generalization failure of a matched-capacity residual MLP over frozen ZCA ViT latents:** Predicting multi-world physics residuals (`z_next - z_nom`) from `(z_t, a_t, c_true)` in a 192-D frozen `LeWM` BatchNorm representation with `600` random/exploratory trajectories (`~9,000` transitions) caused `OracleJEPAAdapter` (`~377k` params) to overfit trajectories and worsen counterfactual MSE vs unadapted `Nominal` (`3.542` vs `2.237`).

![Gate 0 Headroom Check](plots/gate0_headroom.png)

### Locked Stage 1 Gate Summary (Observed vs Pre-Registered Gates)

| Gate | Requirement | Status / Observed Metric |
|---|---|---|
| Baseline sanity (`ALPaCA > Nominal` R1) | Verify linear baseline bug-free | Not executed (`GATE0_STOP`) |
| Gate 0 (Oracle headroom) | `>= +15 pp` CL or `>= 30%` CF MSE vs Nom & CWM | **FAIL (`GATE0_STOP`)**: `+1.0 pp` CL, `-58.3%` / `+34.7%` CF MSE |
| Gate 1 (Two-Factor F2 & F1 AUROC) | `F2 >= 0.90`, `F1 >= 0.85` | Not executed (`GATE0_STOP`) |
| Gate 2 (Paired CF MSE) | `>= 25%` vs `ALPaCA`, `>= 50%` vs `CWM` | Not executed (`GATE0_STOP`) |
| Gate 3 (Closed-loop dual control) | `>= +6 pp` vs `LeMémoire`, `> +3 pp` vs `ALPaCA` | Not executed (`GATE0_STOP`) |

---

## 4. Cumulative Cloud Accounting & Zero-Leak Verification

Hard resource cap: `<= 24 GPU-hours` and `<= $30 USD` gross estimated spend. Actual GPU-hours across all 6 Stage 1 attempts: **`~3.74 GPU-h` (`15.6%` of cap)**.

| Run ID | Profile & Zone | Window (UTC) | GPU-h (est.) | Computed Gross (`plan.py cost` compute+disk) | Outcome |
|---|---|---|---|---|---|
| `psl-nig-cwm-stage1-01` | `g2-standard-4` STD (`us-central1-b`) | `18:00:57 -> 18:22:06` | `0.35` | `~$0.34` (est.) | IAM `objects.list` upload failure; VM deleted |
| `psl-nig-cwm-stage1-02` | `g2-standard-4` STD (`us-central1-b`) | `18:25:43 -> 18:46:42` | `0.35` | `~$0.34` (est.) | `torch.stack` bug; VM deleted |
| `psl-nig-cwm-stage1-03` | `g2-standard-4` SPOT (`us-central1-a`) | `18:50:26 -> 20:03:00` | `1.21` | `~$0.40` (est.) | `GATE0_STOP` under `eps_w=1e-5` ZCA bug; VM deleted |
| `psl-nig-cwm-stage1-04` | `g2-standard-4` SPOT (`us-central1-a`) | `20:09:15 -> 20:10:19` | `0.02` | `~$0.01` (est.) | SPOT preempted at ~1 min; auto-deleted |
| `psl-nig-cwm-stage1-05` | `g2-standard-4` STD (`us-east4-c`) | `20:26:15 -> 20:47:31` | `0.35` | **`$0.34`** (21 min `plan.py cost`, excl. cross-region pull) | Fast `PREFLIGHT_FAIL` (`block_friction=1.0`); VM + `psl-tmp-east4` deleted |
| `psl-nig-cwm-stage1-06` | `g2-standard-4` STD (`us-east4-c`) | `20:58:16 -> 22:25:40` | `1.46` | **`$1.43`** (88 min `plan.py cost`, excl. cross-region pull) | Preflight valid (`RH=5 100%`), Gate 0 **`GATE0_STOP`**; VM + `psl-tmp-east4` deleted |
| **Total (Runs `01–06`)** | — | — | **`~3.74 GPU-h`** | **`~$2.86` compute+disk est.** (+ ~2 cross-region ~16 GiB pulls) | Pending billed Cloud Billing export reconciliation; well under `$30` cap |

**Zero-Leak Check:** `python3 check_readiness.py --strict` passed after `run-06` teardown (`"passed": true`, `"clean_inventories": true`, `0` instances, disks, MIGs, templates, Batch jobs, pending ops, Workflows, and `psl-tmp-east4` subnet verified absent `[]`). Local test suite (`tests/test_nig_cwm.py` + `tests/test_stage1_local.py`) passed (`15 passed in 22.93s`).
