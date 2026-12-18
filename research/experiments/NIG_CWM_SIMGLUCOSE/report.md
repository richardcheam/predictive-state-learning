# Step A Frozen Kill-Test Report — NIG-CWM on `simglucose` (FDA UVA/Padova T1D)

- **Date:** 2026-12-18
- **Branch / Draft PR:** `research/nig-cwm-kill-test` · [Draft PR #19](https://github.com/richardcheam/predictive-state-learning/pull/19) (pre-Step-A head `0c3ebbb00d0725a7f97fe6c419bd43cddb688482`)
- **Execution Environment & Cost:** Local Mac M1 CPU (`device="cpu"`, `torch.set_num_threads(4)`, `num_workers=0`, `animate=False`, `parallel=False`), **`$0.00` cloud spend**, peak RSS **`0.257 GB`** (limit `5.5 GB`), total runtime **`1,379.5 s` (`22m 59.5s`)** (limit `90 min`).
- **Artifacts:** [preflight.json](preflight.json) · [gate0_summary.json](gate0_summary.json) · [stage_a_results.json](stage_a_results.json) · [preflight.png](plots/preflight.png) · [gate0_headroom.png](plots/gate0_headroom.png)
- **Final Verdict:** **`GATE0_NO_HEADROOM_SIMGLUCOSE`** — Preflight passed cleanly (`probe_val_r2 = 0.9937`, `probe_val_rmse_mgdl = 5.84 mg/dL`, `p0_meal_60g_delta_bg_h6 = -29.49 mg/dL`, `nominal_cl_tir_pct = 93.59%`, `nominal_cl_hypo_pct = 2.90%`). However, at **Gate 0 (`n = 100` paired `Regime 1 + Regime 2` shifted episodes)**, privileged `Oracle` (`oracle_zero_init_max_diff = 0.0`) missed the locked headroom thresholds against `Nominal` (`+6.48 pp < +15.0 pp` TIR; `-48.48% < -50.0%` relative hypoglycemia `< 70 mg/dL`; `-39.41% < -50.0%` LBGI; `+1.03% < +30.0%` paired counterfactual raw latent MSE reduction). Per the locked stopping rule, execution halted cleanly at Gate 0 before Gates 1–3 (`ALPaCA-JEPA`, `LeMémoire`, `NIG-CWM` closed-loop / OOD sweep) without post-hoc threshold or hyperparameter tuning.

---

## 1. Frozen Setup & Diagnostics Prior to Gate 0

- **Simulator & Patient Split:** `simglucose==0.2.11` (`MIT`, 1-min internal UVA/Padova ODE substeps aggregated to `dt = 20 min`, `72` steps = `24 h`, `AR(1)` GuardianRT-scale CGM noise `sigma = 6.5 mg/dL`, `rho = 0.70`). Disjoint split across 30 virtual patients: `TRAIN_PATIENTS` (`18`: `adult#001..006`, `adolescent#001..006`, `child#001..006`), `TEST_PATIENTS` (`12`: `#007..010` per cohort), `NOMINAL_ADULT_PATIENTS` (`adult#001..006`).
- **Frozen Representation:** 1D-CNN `SIGRegJEPAEncoder` (`L = 12` steps = `4 h`, `z_dim = 32`) trained with `LeJEPA` (`L_1step + L_rollout + 1.5 * sigreg_loss` scaled Epps–Pulley test, `n_knots = 13`, `n_slices = 64`) on `120` deconfounded `pretrain_nominal` exploratory episodes, with `P_0` (`NominalT1DPredictor`, 3-frame history) calibrated on `60` unshifted `pretrain_adult_nominal` episodes on frozen `(z, a)` sequences and `GlucoseReadoutHead` fitted strictly on frozen train-patient latents. Evaluation used **raw 32-D SIGReg latent space** (zero ZCA whitening).
- **Preflight Repair Summary:** Early preflight failures (`Attempt 1`: latent norm collapse `std = 0.0138`, `R² = 0.8426`; `Attempt 2`: `R² = 0.9698` but `52.27%` TIR / `17.92%` hypo) traced to (1) confounded nominal basal-bolus pretraining giving `P_0` inverted insulin sensitivity (`+3.8 mg/dL` vs true `-38.3 mg/dL` at `H = 6`) and (2) `H = 6` MPC inter-meal bolus stacking. Switching pretraining to deconfounded exploratory boluses + nominal-adult `P_0` calibration and `H = 8` (`160 min`) MPC with an observable-IOB non-stacking cap identically across all comparators cleared every Preflight bar prior to unlocking Gate 0.

| Preflight Check | Observed Value | Locked Threshold | Status |
|---|---|---|---|
| Frozen glucose probe `R²` (`35` held-out eps) | **`0.9937`** (`RMSE = 5.84 mg/dL`) | `>= 0.90` | **PASS** |
| Latent marginal std mean (raw SIGReg) | **`0.9042`** | Non-collapsed | **PASS** |
| Causal `P_0` dose response (`60g` meal, `H=6`, `0.60 - 0.0 U/min`) | **`-29.49 mg/dL`** | `< 0` | **PASS** |
| Nominal closed-loop TIR (`70–180 mg/dL`, `n = 25` eps) | **`93.59%`** | `>= 70.0%` | **PASS** |
| Nominal closed-loop Hypo (`< 70 mg/dL`, `n = 25` eps) | **`2.90%`** (`LBGI = 0.648`) | `<= 5.0%` | **PASS** |

![Step A Preflight Gate](plots/preflight.png)

---

## 2. Gate 0 — Privileged Oracle Headroom Check (`n = 100` Paired `R1 + R2` Episodes)

- **Oracle Optimization Check:** `OracleT1DAdapter` (`zero_init_max_diff = 0.0`, `best_epoch = 24` on `180` multi-world `train` episodes) improved held-out chunk MSE substantially over initialization (`P_0`): **`1-step: 0.06054 -> 0.04021` (`-33.58%`)** and **`5-step: 0.17925 -> 0.07510` (`-58.10%`)**.

| Metric (`R1 + R2` Combined, `n = 100` paired eps) | `Nominal` (`P_0`) | `CWM` (Additive) | `Oracle` (`P` + `c_true`) | Oracle vs `Nom` / `CWM` | Locked Gate 0 Bar | Verdict |
|---|---|---|---|---|---|---|
| Closed-loop TIR (`70–180 mg/dL`, `H = 8`) | `69.14%` | `64.07%` | **`75.62%`** | `+6.48 pp` / `+11.55 pp` | `>= +15.0 pp` vs both | **FAIL** |
| Closed-loop Hypo (`< 70 mg/dL`) | `14.84%` | `16.04%` | **`7.64%`** | **`-48.48%`** / **`-52.35%`** | `>= 50.0%` rel. red. vs both | **FAIL** (`1.52 pp` short vs Nom) |
| Closed-loop LBGI | `24.65` | `21.20` | **`14.94`** | `-39.41%` / `-29.55%` | `>= 50.0%` rel. red. vs both | **FAIL** |
| Paired CF MSE (raw 32-D latent, `0.5x–3.0x`) | `0.5058` | `0.9158` | **`0.5005`** | `+1.03%` / `+45.35%` | `>= 30.0%` vs both | **FAIL** |
| Paired CF CI (`Nom - Ora`, `2000` bootstrap) | — | — | — | `mean +0.0052`, `95% CI [-0.0490, +0.0602]` | Strictly positive / `>= 30%` | **FAIL** |

*(Note: `gate0_summary.json` serialized raw latent CF MSE and closed-loop TIR/Hypo/LBGI upon Gate 0 halt before Gates 1–3; decoded CF `mg/dL` RMSE was only aggregated in the unreached Gates 1–3 summary block, while frozen validation glucose readout RMSE is `5.84 mg/dL`.)*

![Step A Gate 0 Headroom Check](plots/gate0_headroom.png)

---

## 3. Gates 1–3 Summary & Failure Analysis

| Gate | Requirement | Status (`stage_a_results.json`) |
|---|---|---|
| Preflight | Probe `R² >= 0.90`, Nominal TIR `>= 70%`, Hypo `<= 5%` | **PASS** (`0.9937`, `93.59%`, `2.90%`) |
| **Gate 0 (Oracle headroom)** | `>= +15 pp` TIR or `>= 50%` Hypo/LBGI red. or `>= 30%` CF MSE vs `Nom` & `CWM` | **FAIL (`GATE0_NO_HEADROOM_SIMGLUCOSE`)** (`+6.48/+11.55 pp`, `-48.48%/-52.35%`, `+1.03%/+45.35%`) |
| Baseline Sanity (`ALPaCA > Nom` R1) | Linear competitor sanity check | Not executed (halted at Gate 0) |
| Gate 1 (`F2` & `F1` AUROC) | `F2 >= 0.90`, `F1 >= 0.85` | Not executed (halted at Gate 0) |
| Gate 2 (Paired CF MSE) | `>= 25%` vs `ALPaCA`, `>= 50%` vs `CWM` | Not executed (halted at Gate 0) |
| Gate 3 (Closed-loop R1+R2+R4 + R0) | `>= +6 pp` TIR (or `-30%` hypo) vs `LeMémoire`, `> +3 pp` vs `ALPaCA`, R0 `<= 2 pp` | Not executed (halted at Gate 0) |

### Failure Analysis (Directly Observed)
1. **Why Closed-Loop Margin Compressed Below `+15 pp` (`69.14% -> 75.62%`):** Although `Oracle` cut closed-loop hypoglycemia from `14.84%` to `7.64%` (`-48.48%`, missing the `-50.0%` Gate 0 bar by `1.52 pp`) and reduced held-out 5-step rollout MSE by `-58.1%`, the shared clinical MPC baseline (clinical meal bolus prior + observable-IOB non-stacking guard + PLGS `< 80 mg/dL` suspend) already kept unadapted `Nominal` at `69.14%` TIR under `R1 + R2`, leaving insufficient unshifted-vs-shifted TIR headroom (`+6.48 pp`) for a `+15 pp` closed-loop jump.
2. **Why Paired Counterfactual Latent MSE Dropped Only `+1.03%` Despite `-58.1%` Chunk Val Reduction:** Read-only inspection of `collect_t1d_paired_counterfactuals` (`task-1493`) revealed that **`28/100` counterfactual branch contexts started already in hypoglycemia (`< 70 mg/dL`, down to `22.3–31.8 mg/dL`)** because odd prefix episodes injected fixed adult basal `0.022 U/min` regardless of patient cohort (`child` basal `~0.008 U/min`), pushing `0.5x..3.0x` post-branch trajectories toward CGM sensor clipping (`39 mg/dL`) and mismatched latent scales (`0.5058` Nominal MSE vs `0.1793` multi-world validation MSE). Per the frozen protocol rule, neither the counterfactual harness nor Gate 0 thresholds were modified post-hoc.
