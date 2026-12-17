# Next action · 17 December 2026

**NIG-CWM Stage 1 halted faithfully at pre-registered Gate 0 (`GATE0_STOP`); zero active cloud compute or GPU spend authorized.** Under explicit owner Stage 1 authorization (`2026-12-17`), staged pinned `LeWM` PushT assets (`quentinll/lewm-pusht` + `HazelNam/anygoal`) in GCS with SHA-256 verification and executed headless Compute Engine L4 preflight + Gate 0 on branch `research/nig-cwm-kill-test` ([Draft PR #19](https://github.com/richardcheam/predictive-state-learning/pull/19)).

- **Stage 1 parity & Gate 0 outcome ([stage1_report.md](experiments/NIG_CWM/stage1_report.md)):**
  - **Nominal parity passed:** `relative_eps=0.05` ZCA whitening (`eff_eps=0.04073`) + `block_friction=0.0` / `with_target=True` PushT alignment achieved `100%` (`1.0`) H5 GT action replay (`2.61e-5 px` err), `0.00201` / `0.0293` 1-step raw/whitened `P_0` MSE, and **`100%` (`1.0`) closed-loop CEM under official `receding_horizon=5` (`10` blocks, `9.32 px` final pos err)**.
  - **Gate 0 stopped (`GATE0_STOP`):** Warm-started `receding_horizon=2` (`20` blocks) collapsed nominal CEM to `0.0%` (`oracle = 0.01`, `cwm = 0.0`), and the matched-capacity `OracleJEPAAdapter` (`~377k` params, `c_true`) failed to generalize out-of-sample on paired counterfactuals across Regimes 1 & 2 (`oracle_cf_mse = 3.542` vs `nominal_cf_mse = 2.237`, `-58.3%`; `cwm = 5.425`). Per the frozen Gate 0 stopping rule, Gates 1–3 (`NIG-CWM`, `ALPaCA-JEPA`, `LeMémoire`) were **not** run.
  - **Cloud accounting & cleanup:** `~3.74 GPU-h` total across runs `01–06` (`~$2.86` est. compute+disk gross via `plan.py cost` + cross-region US artifact pulls, well within `<= 24 GPU-h` and `<= $30 USD`). `psl-nig-cwm-stage1-06` and temporary subnet `psl-tmp-east4` were deleted; `check_readiness.py --strict` confirmed `0` active resources (`"passed": true`).
- **Local tests:** `python3 -m pytest --noconftest tests/test_nig_cwm.py tests/test_stage1_local.py -v` (`15 passed in 22.93s`).

## Preserved GCP & archive baseline (unchanged)

- **Frozen GCP & archive baseline:** Least-privilege `psl-workflows` IAM, live-qualified Cloud Workflows supervision (`000005-e62`), closed Batch CPU qualification (`1216c`/`1216b`), verified Google Drive archives (`13,302` files / `43.766 GiB` + `41`-file `qualification-2026-12-17` bundle; LaCie/local untouched), pinned TaCo/SmolWAM artifacts, and verified Stage 1 GCS artifacts (`gs://predictive-state-learning-p1-artifacts/runs/psl-nig-cwm-stage1-06/`) remain preserved (`0` active compute).

## Time-sensitive decisions & next owner gates

1. **18 December 06:00 UTC · ContactWorld registry.** **Recommendation:** approve a bounded 14-day retention extension (to **1 January 2027 06:00 UTC**, ~US$0.44 gross) rather than rushing an `immutableTags` toggle window.
2. **30 December 11:51 UTC · TaCo retention.** **Recommendation:** extend retention of pinned `taco@sha256:34cc70...`, `inputs.tar#1797421845041317`, and `bundle04.tar.gz#1797429822679277` (review again 28 December).
3. Review stacked Draft PRs #16, #17, #18, and #19 (`research/nig-cwm-kill-test`) without merging.
4. **Protocol/experimentation pause:** Do not modify or re-run Stage 1 (`GATE0_STOP` under frozen protocol) without explicit owner direction (e.g., whether to close `NIG-CWM` PushT or test a separate approved CEM/head protocol later). Closed investigations (E01, WM01, OC01, LP01/02, JW01, P1, P2-A, SmolWAM branching, ContactWorld Q1, Route B, AnyGoal) and sealed splits (E01, P2-A, AnyGoal) remain closed/sealed.