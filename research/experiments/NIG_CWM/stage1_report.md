# NIG-CWM Stage 1 Kill-Test Report (Frozen LeWM PushT)

- **Date:** 2026-12-18
- **Branch / Draft PR:** `research/nig-cwm-kill-test` · [Draft PR #19](https://github.com/richardcheam/predictive-state-learning/pull/19) (base `research/contactworld-system-readiness` @ `c5303a668ebfaef40fc0a40a4a125d265c48c50a`)
- **Pinned Runner Bundles:**
  - `run-08` (Final Reachable-Goal & Appendix A-Aligned Gate 0 Check): `gs://predictive-state-learning-p1-artifacts/inputs/psl-nig-cwm-stage1/nig_cwm_code_v6.tar.gz#1797586955876384` (`40,122` B, SHA-256 `9643b88fd36418bfa3bd7cc26e75d8edcffc64b8b89ea0014ea8ec95c6f0b778`)
  - `run-07` (Gate 0 Harness Repair): `.../nig_cwm_code_v5.tar.gz#1797552160538799` (`36,550` B, SHA-256 `957ee9676dcb11fa0e79548f3c6fc5899fe58f11004eeffbdf7f46ac08b90dd5`)
  - `run-06` (Initial Gate 0): `.../nig_cwm_code_v4.tar.gz#1797540989719308` (`33,593` B, SHA-256 `32454d62c85bf5a911c5cb49ca05614675cab3db25e254d170b3dc7f486ef073`)
- **Raw Result Artifacts (`run-08`):** [preflight_diagnostics.json](preflight_diagnostics.json) · [gate0_summary.json](gate0_summary.json) · [stage1_results.json](stage1_results.json)
- **Final Verdict:** **`GATE0_CONFIRMED_NO_HEADROOM`** (Frozen-`LeWM` PushT permanently closed) — Fixing reachable held-out H5 goal sampling drove unshifted `Nominal` CEM closed-loop success from `0.0%` to **`100.0%` (`20/20`)** cleanly passing the hard `>= 70%` preflight gate. With `E(o_t)` strictly frozen, trainable predictor `P` + zero-init 3-frame `Oracle` reduced held-out multi-world `val` MSE (`1-step: 0.0907 -> 0.0649`, `-28.5%`; `5-step: 0.2738 -> 0.1542`, `-43.7%`) and beat both `Nominal` and `CWM` across all spaces on paired counterfactuals. However, under the locked Gate 0 threshold across combined Regimes 1 + 2 (`n=100` paired eps), the clean reachable-goal Oracle achieved **`+27.27%`** raw counterfactual MSE reduction vs `Nominal` (`0.04905` vs `0.06744`, 95% paired CI `[+0.01261, +0.02476]`; missing the `>= +30.0%` bar by `2.73 pp`) and **`+10.0 pp`** / **`+14.0 pp`** closed-loop CEM gain (`29.0%` vs `19.0%` Nominal / `15.0%` CWM; missing `>= +15.0 pp`). Per the locked protocol and Finality Rule, Stage 1 stopped permanently at Gate 0, Gates 1–3 were **not** executed, and zero thresholds or hyperparameters were tuned post-hoc.

---

## 1. Pinned Cloud Artifacts & SHA-256 Receipts (`psl-nig-cwm-stage1-08`)

| Role | GCS URI / Image Digest | Exact Bytes | SHA-256 |
|---|---|---|---|
| Container image | `us-central1-docker.pkg.dev/predictive-state-learning/psl-smolwam/nig-cwm@sha256:005e3cef...` | Immutable digest | `005e3cef00fe1273950d6f2e378c9ffb2626e8557609b97a212f0f658e93d60b` |
| Frozen `LeWM` weights | `.../inputs/psl-nig-cwm-stage1/weights.pt#1797528680935186` | `72,290,721` | `48938400ae3464c9680731287f583a9cb516f55a8ec64ea13a91be47fb15b607` |
| `LeWM` config | `.../inputs/psl-nig-cwm-stage1/config.json#1797528678106635` | `1,313` | `2564086e961e7b5c7c04dffc451091115b389a590645ff19653c64fd0bc16e09` |
| PushT expert H5 (`.zst`) | `.../inputs/psl-nig-cwm-stage1/pusht_expert_train.h5.zst#1797529382135311` | `13,136,247,974` | `7cfbd6d90fa2f27876379a5ff169715a36ed82edbda64f9e5b5bfa34d212f318` |
| Stage 1 code bundle (`v6`) | `.../inputs/psl-nig-cwm-stage1/nig_cwm_code_v6.tar.gz#1797586955876384` | `40,122` | `9643b88fd36418bfa3bd7cc26e75d8edcffc64b8b89ea0014ea8ec95c6f0b778` |
| `run-08` `receipt.json` | `.../runs/psl-nig-cwm-stage1-08/receipt.json#1797589060065622` | `1,398` | Verified match (`exit_code: 0`) |
| `run-08` `preflight_diagnostics.json` | `.../runs/psl-nig-cwm-stage1-08/preflight_diagnostics.json#1797589060734513` | `1,561` | `4140d53e7e4c56124a5e5a27b2d3a9b40aa9d074f7d3897b282d9b0cdde05357` |
| `run-08` `gate0_summary.json` | `.../runs/psl-nig-cwm-stage1-08/gate0_summary.json#1797589061403571` | `2,082` | `792bcd856ee51106f55dd4ce201ad0fd283ef53979a885737d71490999a64c21` |
| `run-08` `stage1_results.json` | `.../runs/psl-nig-cwm-stage1-08/stage1_results.json#1797589062040965` | `3,975` | `d2fd7387a4ba325f43c3924460b094a57b43d50e483cc78e619d38118418e33a` |
| `run-08` `runtime.log` | `.../runs/psl-nig-cwm-stage1-08/runtime.log#1797589062875013` | `4,560` | `60566d15a26ea235b61b15e230cd01a8a426fcf2b400c14bd33b4683b790a212` |
| `run-08` `bootstrap.log` | `.../runs/psl-nig-cwm-stage1-08/bootstrap.log#1797589063588707` | `20,404` | `3806c2485080d63e53cd916b6bc1039acaae1657370dc13454bba896414be051` |
| `run-08` `stage1_bundle.tar.gz` | `.../runs/psl-nig-cwm-stage1-08/stage1_bundle.tar.gz#1797589059391039` | `2,611` | `db91f8872540e8c300fd6373828b515d20e6d38934f7f53a7e020ed54f61cca0` |

GCS prefix root: `gs://predictive-state-learning-p1-artifacts/` (HF source pins: `quentinll/lewm-pusht` model @ `22b330c2` & dataset @ `655cd446`; `HazelNam/anygoal` @ `b27f9dac`, `anygoal_manifest.json#1797528677591146`).

---

## 2. Root-Cause Fixes & Hard Preflight Parity (`run-08`)

Before booting `psl-nig-cwm-stage1-08`, local inspection identified why `run-07` failed unshifted CEM (`0.0%`) and why `-26.8%` val MSE contrasted with `-4.23%` paired CF:
1. **Unreachable Out-of-Distribution Goals (`0.0%` -> `100.0%`):** `run-07`'s `_make_reachable_episode` pushed with `0.85 * unit + N(0, 0.2)` (`~4.1 sigma` relative to H5 `action_std = 0.208`) for `5–6` blocks, driving poses along borders outside `LeWM P_0` support. Replacing this with `250` disjoint held-out H5 start–trajectory pairs (`h5_goal_pool_size = 250`) and `eval_blocks = 10` (`RH=5`) restored unshifted nominal closed-loop CEM success to **`100.0%` (`1.0`, `n = 20`)**.
2. **Action Support, `sample_physics("train")` Coverage & Predictor Adaptation:** Scaled training exploration (`[-0.50, 0.50]`, including `20%` gentle free-space probes) and paired CF branches (`[-0.48, 0.48]`) to PushT's support; added `kind == 3` in `sample_physics("train")` so stick-slip and hidden walls co-occur during training (enclosing R2 support while keeping R3 OOD unseen) and widened gains to `[0.50, 1.65]`; and enabled `P` backbone adaptation (`_TrainablePredictorBackbone`, BatchNorm kept `.eval()`, `E` strictly frozen) + combined 1-step all-step + 5-step rollout loss across all four trainable models.

| Preflight Check (`run-08`) | Observed Result | Notes |
|---|---|---|
| Render parity (`with_target=True` vs `False`) | **`True`** (`L1 = 0.502` vs `2.332`) | Embedding MSE: init `0.00189`, goal `0.00100` |
| H5 GT action replay (`5` blocks) | **`100%` (`1.0`)** | Mean pos err `2.52e-5 px`, angle err `0.0 rad` |
| Open-loop frozen `P_0` MSE (Sim `1` / `5`-step Raw) | **`0.00261` / `0.00620`** | H5 raw: `0.00201` / `0.01182` |
| Open-loop frozen `P_0` MSE (H5 `1` / `5`-step Diag / ZCA) | `0.00289 / 0.01553` (Diag) · `0.02931 / 0.10892` (ZCA) | `N = 2,735` frames (`eff_eps = 0.04073`) |
| Nominal CEM on H5 expert starts (`RH=5`, `10` blocks) | **`100%` (`1.0`)** | Final pos err `9.41 px`, CEM cost `51.81 -> 0.808` |
| **Hard Gate: Nominal CEM on reachable Sim pairs (`n=20`, `RH=5`)** | **`100%` (`1.0`) — PASS** | Cleared `>= 70%` hard gate cleanly (`h5_goal_pool_size = 250`) |

![Preflight Nominal Parity](plots/preflight_parity.png)

---

## 3. Final Gate 0 Headroom Verification (`run-08`: `GATE0_CONFIRMED_NO_HEADROOM`)

| Metric (Regimes 1 + 2 Combined, `n=100` paired eps) | `Nominal LeWM` (`P_0`) | `CWM` (Additive) | `Oracle` (`P` + `c_true`) | Oracle Gain vs Nom / CWM | 95% Paired CI (`Nom - Ora`) | Gate 0 Bar | Verdict |
|---|---|---|---|---|---|---|---|
| Closed-loop success — Combined (`RH=5`, `10` blk) | `0.19` (`19.0%`) | `0.15` (`15.0%`) | **`0.29` (`29.0%`)** | `+10.0 pp` / `+14.0 pp` | — | `>= +15.0 pp` vs both | **FAIL** |
| Closed-loop breakdown: `R1` (Mult) / `R2` (Switch) | `0.0%` (`R1`) / `38.0%` (`R2`) | — | **`30.0%` (`R1`)** / `28.0%` (`R2`) | `+30.0 pp` (`R1`) / `-10.0 pp` (`R2`) | — | Diagnostic split | — |
| **Paired CF MSE — Raw Space (Primary)** | `0.06744` | `0.10950` | **`0.04905`** | **`+27.27%`** / `+55.21%` | `[+0.01261, +0.02476]` | `>= +30.0%` vs both | **FAIL** |
| Raw CF breakdown: `R1` (Mult) / `R2` (Switch) | `0.08813` (`R1`) / `0.04675` (`R2`) | — | **`0.05793` (`R1`)** / **`0.04017` (`R2`)** | `+34.27%` (`R1`) / `+14.07%` (`R2`) | — | Diagnostic split | — |
| Paired CF MSE — Diagonal Std Space | `0.09532` | `0.15482` | **`0.06906`** | **`+27.54%`** / `+55.39%` | `[+0.01793, +0.03526]` | `>= +30.0%` vs both | **FAIL** |
| Paired CF MSE — ZCA Whitened Space | `0.83563` | `1.35807` | **`0.62234`** | **`+25.52%`** / `+54.17%` | `[+0.14695, +0.28986]` | `>= +30.0%` vs both | **FAIL** |
| Gate 0 combined headroom verdict | — | — | — | Halted permanently at Gate 0 | Clear improvement on R1, insufficient on R2 | Either CL or CF bar | **`GATE0_CONFIRMED_NO_HEADROOM`** |

### Scientific Interpretation
- **Clean Diagnostic Separation Between Regimes 1 & 2:** Unlike `run-06`/`run-07`, the repaired harness functioned as designed: unshifted Nominal scored **`100%`**, `Oracle` started identically to `P_0` (`oracle_zero_init_max_diff = 0.0`), learned strong held-out validation gains (`1-step: 0.09075 -> 0.06489`, `-28.5%`; `5-step: 0.27381 -> 0.15420`, `-43.7%` at best epoch `40`), and delivered large gains on **Regime 1** (`+34.3%` CF MSE reduction, `0% -> 30%` closed-loop success).
- **Why Locked Combined Gate 0 Failed (`27.27% < 30%` and `+10/+14 pp < +15 pp`):** On **Regime 2** (static stiction threshold + invisible wall boundaries), the frozen 192-D single-frame ViT-tiny `LeWM` CLS embedding lacks explicit force, static friction hysteresis, or unseen wall-geometry state channels, yielding only `+14.07%` CF reduction and `-10.0 pp` closed-loop difference (`28%` vs `38%`) even with privileged ground-truth `c_true`. Combined across `R1 + R2`, Oracle fell short of both pre-registered bars (`+27.27%` vs `>= +30%`; `+10/+14 pp` vs `>= +15 pp`). Per the locked protocol, frozen-`LeWM` PushT is permanently closed here without spending Gates 1–3 GPU budget or loosening gates.

![Gate 0 Headroom Check](plots/gate0_headroom.png)

### Locked Stage 1 Gate Summary (`run-08`)

| Gate | Requirement | Status / Observed Metric (`run-08`) |
|---|---|---|
| Baseline sanity (`ALPaCA > Nominal` R1) | Verify linear baseline bug-free | Not executed (`GATE0_CONFIRMED_NO_HEADROOM`) |
| **Gate 0 (Oracle headroom)** | `>= +15 pp` CL or `>= 30%` CF MSE vs Nom & CWM | **FAIL (`GATE0_CONFIRMED_NO_HEADROOM`)**: `+10.0/+14.0 pp` CL (`29%` vs `19%/15%`), `+27.27%` / `+55.21%` raw CF |
| Gate 1 (Two-Factor F2 & F1 AUROC) | `F2 >= 0.90`, `F1 >= 0.85` | Not executed (closed per Finality Rule) |
| Gate 2 (Paired CF MSE) | `>= 25%` vs `ALPaCA`, `>= 50%` vs `CWM` | Not executed (closed per Finality Rule) |
| Gate 3 (Closed-loop dual control) | `>= +6 pp` vs `LeMémoire`, `> +3 pp` vs `ALPaCA` | Not executed (closed per Finality Rule) |

---

## 4. Cumulative Cloud Accounting & Zero-Leak Verification (`run-01..08`)

Hard resource cap: `<= 24 GPU-hours` and `<= $30 USD` gross estimated spend. Actual GPU-hours across all 8 Stage 1 runs: **`~5.08 GPU-h` (`21.2%` of cap)**.

| Run ID | Profile & Zone | Window (UTC) | GPU-h (est.) | Computed Gross (`plan.py cost` compute+disk) | Outcome |
|---|---|---|---|---|---|
| `psl-nig-cwm-stage1-01` | `g2-standard-4` STD (`us-central1-b`) | `18:00:57 -> 18:22:06` | `0.35` | `~$0.34` (est.) | IAM `objects.list` upload failure; VM deleted |
| `psl-nig-cwm-stage1-02` | `g2-standard-4` STD (`us-central1-b`) | `18:25:43 -> 18:46:42` | `0.35` | `~$0.34` (est.) | `torch.stack` bug; VM deleted |
| `psl-nig-cwm-stage1-03` | `g2-standard-4` SPOT (`us-central1-a`) | `18:50:26 -> 20:03:00` | `1.21` | `~$0.40` (est.) | `GATE0_STOP` under `eps_w=1e-5` ZCA bug; VM deleted |
| `psl-nig-cwm-stage1-04` | `g2-standard-4` SPOT (`us-central1-a`) | `20:09:15 -> 20:10:19` | `0.02` | `~$0.01` (est.) | SPOT preempted at ~1 min; auto-deleted |
| `psl-nig-cwm-stage1-05` | `g2-standard-4` STD (`us-east4-c`) | `20:26:15 -> 20:47:31` | `0.35` | **`$0.34`** (`21 min` `plan.py cost`, excl. cross-region pull) | Fast `PREFLIGHT_FAIL` (`block_friction=1.0`); VM + `psl-tmp-east4` deleted |
| `psl-nig-cwm-stage1-06` | `g2-standard-4` STD (`us-east4-c`) | `20:58:16 -> 22:25:40` | `1.46` | **`$1.43`** (`88 min` `plan.py cost`, excl. cross-region pull) | Preflight valid (`RH=5 100%`), Gate 0 `GATE0_STOP`; VM + `psl-tmp-east4` deleted |
| `psl-nig-cwm-stage1-07` | `g2-standard-4` STD (`us-central1-b`) | `00:03:32 -> 00:45:34` | `0.72` | **`$0.70`** (`43 min` `plan.py cost`, zero cross-region pull) | Gate 0 Repair (`run-07`), unreachable goals `0%`; VM deleted |
| `psl-nig-cwm-stage1-08` | `g2-standard-4` STD (`us-central1-b`) | `09:43:01 -> 10:19:58` | `0.62` | **`$0.60`** (`37 min` `plan.py cost`, zero cross-region pull) | **Final check (`100%` nom parity, `27.27%` / `+10/+14pp` Gate 0)** -> **`GATE0_CONFIRMED_NO_HEADROOM`**; VM deleted |
| **Total (Runs `01–08`)** | — | — | **`~5.08 GPU-h`** | **`~$4.16` compute+disk est.** (+ ~2 earlier `us-east4` pulls) | Pending billed Cloud Billing export reconciliation; well under `$30` cap |

**Zero-Leak Check:** `python3 check_readiness.py --strict` passed immediately after `psl-nig-cwm-stage1-08` deletion (`"passed": true`, `"clean_inventories": true`, `0` instances, disks, MIGs, templates, Batch jobs, pending ops, and Workflows). Local test suite (`tests/test_nig_cwm.py` + `tests/test_stage1_local.py`) passed (`16 passed in 20.69s`).
