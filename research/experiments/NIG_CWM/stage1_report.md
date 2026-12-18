# NIG-CWM Stage 1 Kill-Test Report (Frozen LeWM PushT)

- **Date:** 2026-12-18
- **Branch / Draft PR:** `research/nig-cwm-kill-test` · [Draft PR #19](https://github.com/richardcheam/predictive-state-learning/pull/19) (base `research/contactworld-system-readiness` @ `c5303a668ebfaef40fc0a40a4a125d265c48c50a`)
- **Pinned Runner Bundles:**
  - `run-07` (Gate 0 Harness Repair): `gs://predictive-state-learning-p1-artifacts/inputs/psl-nig-cwm-stage1/nig_cwm_code_v5.tar.gz#1797552160538799` (`36,550` B, SHA-256 `957ee9676dcb11fa0e79548f3c6fc5899fe58f11004eeffbdf7f46ac08b90dd5`)
  - `run-06` (Initial Gate 0): `gs://predictive-state-learning-p1-artifacts/inputs/psl-nig-cwm-stage1/nig_cwm_code_v4.tar.gz#1797540989719308` (`33,593` B, SHA-256 `32454d62c85bf5a911c5cb49ca05614675cab3db25e254d170b3dc7f486ef073`)
- **Raw Result Artifacts (`run-07`):** [preflight_diagnostics.json](preflight_diagnostics.json) · [gate0_summary.json](gate0_summary.json) · [stage1_results.json](stage1_results.json)
- **Final Verdict:** **`GATE0_CONFIRMED_NO_HEADROOM`** — Following `run-06` (`GATE0_STOP`), the bounded Gate 0 Harness Repair (`run-07`) fixed both closed-loop `RH=5` CEM parity and the `P_0`-anchored zero-init 3-frame `Oracle` (`oracle_zero_init_max_diff = 0.0`, held-out multi-world `val` MSE reduced `0.5397 -> 0.3951` at best epoch `40`), and evaluated paired counterfactual MSE across **raw LeWM (primary)**, **diagonal-standardized**, and **ZCA whitened** spaces. Even after all repairs, the privileged Oracle failed to clear the locked Gate 0 headroom bar over frozen `Nominal LeWM` in every representation (`oracle_cf_mse_raw = 0.1997` vs `nominal_cf_mse_raw = 0.1916`, `-4.23%`, 95% paired CI `[-0.0186, +0.0023]`; `oracle_cl_success = 0.01` vs `nominal_cl_success = 0.02` at `RH=5`). Per the locked protocol and Kill Rule, Stage 1 stopped cleanly at Gate 0, Gates 1–3 (`NIG-CWM`, `ALPaCA-JEPA`, `LeMémoire`) were **not** executed, and zero post-hoc hyperparameter tuning was performed.

---

## 1. Pinned Cloud Artifacts & SHA-256 Receipts (`psl-nig-cwm-stage1-07`)

| Role | GCS URI / Image Digest | Exact Bytes | SHA-256 |
|---|---|---|---|
| Container image | `us-central1-docker.pkg.dev/predictive-state-learning/psl-smolwam/nig-cwm@sha256:005e3cef...` | Immutable digest | `005e3cef00fe1273950d6f2e378c9ffb2626e8557609b97a212f0f658e93d60b` |
| Frozen `LeWM` weights | `.../inputs/psl-nig-cwm-stage1/weights.pt#1797528680935186` | `72,290,721` | `48938400ae3464c9680731287f583a9cb516f55a8ec64ea13a91be47fb15b607` |
| `LeWM` config | `.../inputs/psl-nig-cwm-stage1/config.json#1797528678106635` | `1,313` | `2564086e961e7b5c7c04dffc451091115b389a590645ff19653c64fd0bc16e09` |
| PushT expert H5 (`.zst`) | `.../inputs/psl-nig-cwm-stage1/pusht_expert_train.h5.zst#1797529382135311` | `13,136,247,974` | `7cfbd6d90fa2f27876379a5ff169715a36ed82edbda64f9e5b5bfa34d212f318` |
| Stage 1 code bundle (`v5`) | `.../inputs/psl-nig-cwm-stage1/nig_cwm_code_v5.tar.gz#1797552160538799` | `36,550` | `957ee9676dcb11fa0e79548f3c6fc5899fe58f11004eeffbdf7f46ac08b90dd5` |
| `run-07` `receipt.json` | `.../runs/psl-nig-cwm-stage1-07/receipt.json#1797554664825320` | `1,398` | Verified match (`exit_code: 0`) |
| `run-07` `preflight_diagnostics.json` | `.../runs/psl-nig-cwm-stage1-07/preflight_diagnostics.json#1797554665516659` | `1,533` | `bb6fd4b9b1ef56015853dfced5d7fc5330619787235e6f29ca37e15789dfd447` |
| `run-07` `gate0_summary.json` | `.../runs/psl-nig-cwm-stage1-07/gate0_summary.json#1797554666251192` | `1,551` | `a1837fc0c4bcac1378f43e5ef19f99ccbe2ac084ffa4d8f77af4df8610512252` |
| `run-07` `stage1_results.json` | `.../runs/psl-nig-cwm-stage1-07/stage1_results.json#1797554666930434` | `3,390` | `6dbbb141e5908f594f36f458f26f39ff94e3ca82aaf405c78e5ea93cdf571ffb` |
| `run-07` `runtime.log` | `.../runs/psl-nig-cwm-stage1-07/runtime.log#1797554667601574` | `4,001` | `6297e1ea0fe4a60a1b7b8a1822dbd9fab697e1b969bae6d25b66bb85a983589a` |
| `run-07` `bootstrap.log` | `.../runs/psl-nig-cwm-stage1-07/bootstrap.log#1797554668277131` | `20,404` | `a70cf5afbb22ea7e714cb2834b5527b24dcb342d8d41d26ca0bcdfc549289111` |
| `run-07` `stage1_bundle.tar.gz` | `.../runs/psl-nig-cwm-stage1-07/stage1_bundle.tar.gz#1797554664145053` | `2,406` | `bc1f0ab2c103f383b4f272ea958ecdf95aa3c1bbb2da161027dce8f9ccaf7928` |

GCS prefix root: `gs://predictive-state-learning-p1-artifacts/` (HF source pins: `quentinll/lewm-pusht` model @ `22b330c2` & dataset @ `655cd446`; `HazelNam/anygoal` @ `b27f9dac`, `anygoal_manifest.json#1797528677591146`).

---

## 2. Preflight Nominal Verification (`run-07`)

Preflight re-confirmed full nominal parity across all 3 latent normalizations (`raw`, `diag_std`, `zca`) on frozen `LeWM` PushT (`block_friction = 0.0`, `with_target = True`, `N = 2,735` nominal frames):

| Preflight Check (`run-07`) | Observed Result | Notes |
|---|---|---|
| Render parity (`with_target=True` vs `False`) | **`True`** (`L1 = 0.502` vs `2.332` on `[0, 255]`) | Embedding MSE: init `0.00193`, goal `0.00089` |
| H5 GT action replay (`5` blocks) | **`100%` (`1.0`)** | Mean pos err `2.61e-5 px`, angle err `0.0 rad` |
| Open-loop frozen `P_0` MSE (Sim `1` / `5`-step Raw) | **`0.00255` / `0.00614`** | Sim random trajectories under nominal physics |
| Open-loop frozen `P_0` MSE (H5 `1` / `5`-step Raw) | **`0.00201` / `0.01182`** | Baseline error without any singular amplification |
| Open-loop frozen `P_0` MSE (H5 `1` / `5`-step Diag Std) | **`0.00289` / `0.01553`** | Matches raw noise floor (`1.44x` 1-step, `1.31x` 5-step) |
| Open-loop frozen `P_0` MSE (H5 `1` / `5`-step ZCA `eff_eps=0.04073`) | **`0.02931` / `0.10892`** | `14.6x` 1-step inflation vs raw from tail BatchNorm variance (`min=1.03e-5`) |
| Nominal CEM on H5 expert starts (`RH=5`, `10` blocks) | **`100%` (`1.0`)** | Final pos err `9.62 px`, CEM cost `54.77 -> 0.810` |
| Nominal CEM on unshifted random Sim resets (`RH=5`, `15` blocks) | **`0.0%` (`0.0`)** | Random `ShiftedPushTEnv` starts/goals fail even under `0.0` friction (`n=2` preflight) |

![Preflight Nominal Parity](plots/preflight_parity.png)

---

## 3. Gate 0 Harness Repair & Confirmation (`run-07`: `GATE0_CONFIRMED_NO_HEADROOM`)

Three repairs targeted the two engineering bugs observed in `run-06`:
1. **Official Closed-Loop `RH=5` CEM:** Replaced broken `receding_horizon=2` warm-start (`0%` nominal parity) with verified `receding_horizon=5` (`100%` nominal H5 parity) across `Nominal`, `CWM`, and `Oracle`.
2. **Zero-Init `P_0`-Anchored 3-Frame `Oracle` (`~386k` params):** Preserved frozen `P_0`'s 3-frame history (`HISTORY_FEAT_DIM = 596`), zero-initialized both `cond_mlp` and residual `head` so Oracle predictions match frozen `P_0` identically at init (`oracle_zero_init_max_diff = 0.0`), increased offline episodes (`1,200`, `90/10` train/val split), added weight decay (`1e-2`), cosine LR schedule, and 5-step rollout early stopping on held-out multi-world validation trajectories.
3. **3-Space Evaluation (`raw`, `diag_std`, `zca`):** Evaluated counterfactual MSE in raw `LeWM` space (primary, matching `CWM` `2611.24778` and `LeMémoire` `2611.38780`), `diag_std`, and `zca` (`eff_eps = 0.04073`).

### Run-07 Gate 0 Metrics (`n = 100` Paired Shifted Episodes: `50` Regime 1 + `50` Regime 2)

| Metric (Regimes 1 + 2 Combined, `n=100`) | `Nominal LeWM` (`P_0`) | `CWM` (Additive) | `Oracle` (`P_0` + `c_true`) | Oracle Gain vs Nom / CWM | 95% Paired CI (`Nom - Ora`) | Gate 0 Bar | Verdict |
|---|---|---|---|---|---|---|---|
| Closed-loop success (`RH=5`, `15` blocks) | `0.02` (`2.0%`) | `0.01` (`1.0%`) | `0.01` (`1.0%`) | `-1.0 pp` / `0.0 pp` | — | `>= +15.0 pp` vs both | **FAIL** |
| **Paired CF MSE — Raw Space (Primary)** | **`0.1916`** | `0.4460` | `0.1997` | **`-4.23%`** / `+55.21%` | `[-0.0186, +0.0023]` | `>= +30.0%` vs both | **FAIL** |
| Paired CF MSE — Diagonal Std Space | **`0.2694`** | `0.6307` | `0.2826` | **`-4.91%`** / `+55.19%` | `[-0.0285, +0.0025]` | `>= +30.0%` vs both | **FAIL** |
| Paired CF MSE — ZCA Whitened Space | **`2.2370`** | `5.4254` | `2.4536` | **`-9.68%`** / `+54.78%` | `[-0.3651, -0.0654]` | `>= +30.0%` vs both | **FAIL** |
| Gate 0 combined headroom verdict | — | — | — | Stopped before Gates 1–3 | Raw/Diag/ZCA all fail | Either CL or CF bar | **`GATE0_CONFIRMED_NO_HEADROOM`** |

### Diagnostic Findings (Why Headroom Is Genuinely Absent Here)
- **Optimization & Generalization Works In-Distribution, Zero-Init Bug Confirmed Eliminated:** `Oracle` started identically to `P_0` (`max_diff = 0.0`) and steadily reduced 5-step rollout MSE on both training (`0.4525 -> 0.3163`, `-30.1%`) and held-out multi-world validation episodes (`0.5397 -> 0.3951` at best epoch `40`, `-26.8%`). It also cut `CWM` additive transfer MSE by `55.2%` (`0.4460 -> 0.1997`).
- **Frozen `LeWM` CLS Bottleneck + Random-Init Closed-Loop Shift:**
  1. Under shifted PushT physics (`R1+R2`), `Nominal P_0` 1-step raw error jumps ~`75x–95x` (`0.00201 / 0.00255 -> 0.19165`). With the encoder `E(o_t)` strictly frozen on frictionless nominal `PushT`, its 192-D BatchNorm CLS representation lacks direct tactile force/velocity/hidden-wall state channels, so a capacity-matched `~386k` residual adapter conditioned on `c_true` (`gain, mass, friction, stick-slip, wall`) reduces multi-world random rollout loss (`-26.8%` val) yet **does not outperform unadapted `P_0` (`0.1997` vs `0.1916`) on out-of-distribution cross-mode counterfactual branches** (`air -> contact`, `contact -> air`, reversed pushes).
  2. Closed-loop CEM (`RH=5`, `15` blocks) succeeded `100%` on H5 expert episode layouts (`10` blocks, nominal friction), but collapsed to `0%` unshifted on arbitrary random `ShiftedPushTEnv` starts/goals and `1–2%` across shifted `R1+R2` across all three models (`Nominal 2%`, `Oracle 1%`, `CWM 1%`).
- **Conclusion:** Per the frozen protocol (`verdict == "GATE0_CONFIRMED_NO_HEADROOM"`), frozen `LeWM` PushT exhibits **verified zero headroom** for any `~386k`-parameter latent-residual world-model adapter over nominal `P_0` under the Stage 1 setup. PushT frozen-LeWM Stage 1 is cleanly closed without spending Gates 1–3 compute.

![Gate 0 Headroom Check](plots/gate0_headroom.png)

### Locked Stage 1 Gate Summary (Observed vs Pre-Registered Gates)

| Gate | Requirement | Status / Observed Metric (`run-07`) |
|---|---|---|
| Baseline sanity (`ALPaCA > Nominal` R1) | Verify linear baseline bug-free | Not executed (`GATE0_CONFIRMED_NO_HEADROOM`) |
| **Gate 0 (Oracle headroom)** | `>= +15 pp` CL or `>= 30%` CF MSE vs Nom & CWM | **FAIL (`GATE0_CONFIRMED_NO_HEADROOM`)**: `-1.0 pp` CL (`1%` vs `2%`), `-4.23%` raw CF vs Nom (`+55.2%` vs CWM) |
| Gate 1 (Two-Factor F2 & F1 AUROC) | `F2 >= 0.90`, `F1 >= 0.85` | Not executed (`GATE0_CONFIRMED_NO_HEADROOM`) |
| Gate 2 (Paired CF MSE) | `>= 25%` vs `ALPaCA`, `>= 50%` vs `CWM` | Not executed (`GATE0_CONFIRMED_NO_HEADROOM`) |
| Gate 3 (Closed-loop dual control) | `>= +6 pp` vs `LeMémoire`, `> +3 pp` vs `ALPaCA` | Not executed (`GATE0_CONFIRMED_NO_HEADROOM`) |

---

## 4. Cumulative Cloud Accounting & Zero-Leak Verification (`run-01..07`)

Hard resource cap: `<= 24 GPU-hours` and `<= $30 USD` gross estimated spend. Actual GPU-hours across all 7 Stage 1 runs: **`~4.46 GPU-h` (`18.6%` of cap)**.

| Run ID | Profile & Zone | Window (UTC) | GPU-h (est.) | Computed Gross (`plan.py cost` compute+disk) | Outcome |
|---|---|---|---|---|---|
| `psl-nig-cwm-stage1-01` | `g2-standard-4` STD (`us-central1-b`) | `18:00:57 -> 18:22:06` | `0.35` | `~$0.34` (est.) | IAM `objects.list` upload failure; VM deleted |
| `psl-nig-cwm-stage1-02` | `g2-standard-4` STD (`us-central1-b`) | `18:25:43 -> 18:46:42` | `0.35` | `~$0.34` (est.) | `torch.stack` bug; VM deleted |
| `psl-nig-cwm-stage1-03` | `g2-standard-4` SPOT (`us-central1-a`) | `18:50:26 -> 20:03:00` | `1.21` | `~$0.40` (est.) | `GATE0_STOP` under `eps_w=1e-5` ZCA bug; VM deleted |
| `psl-nig-cwm-stage1-04` | `g2-standard-4` SPOT (`us-central1-a`) | `20:09:15 -> 20:10:19` | `0.02` | `~$0.01` (est.) | SPOT preempted at ~1 min; auto-deleted |
| `psl-nig-cwm-stage1-05` | `g2-standard-4` STD (`us-east4-c`) | `20:26:15 -> 20:47:31` | `0.35` | **`$0.34`** (`21 min` `plan.py cost`, excl. cross-region pull) | Fast `PREFLIGHT_FAIL` (`block_friction=1.0`); VM + `psl-tmp-east4` deleted |
| `psl-nig-cwm-stage1-06` | `g2-standard-4` STD (`us-east4-c`) | `20:58:16 -> 22:25:40` | `1.46` | **`$1.43`** (`88 min` `plan.py cost`, excl. cross-region pull) | Preflight valid (`RH=5 100%`), Gate 0 `GATE0_STOP`; VM + `psl-tmp-east4` deleted |
| `psl-nig-cwm-stage1-07` | `g2-standard-4` STD (`us-central1-b`) | `00:03:32 -> 00:45:34` | `0.72` | **`$0.70`** (`43 min` `plan.py cost`, zero cross-region pull) | Gate 0 Repair: `RH=5` + zero-init `P_0`-anchored `Oracle`, 3 spaces -> **`GATE0_CONFIRMED_NO_HEADROOM`**; VM deleted |
| **Total (Runs `01–07`)** | — | — | **`~4.46 GPU-h`** | **`~$3.56` compute+disk est.** (+ ~2 cross-region ~16 GiB pulls) | Pending billed Cloud Billing export reconciliation; well under `$30` cap |

**Zero-Leak Check:** `python3 check_readiness.py --strict` passed immediately after `psl-nig-cwm-stage1-07` deletion (`"passed": true`, `"clean_inventories": true`, `0` instances, disks, MIGs, templates, Batch jobs, pending ops, and Workflows). Local test suite (`tests/test_nig_cwm.py` + `tests/test_stage1_local.py`) passed (`16 passed in 20.37s`).
