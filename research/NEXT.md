# Next action · 17 December 2026

**NIG-CWM Stage 0 passed · hard pause gate before Stage 1.** Under explicit owner Stage 0 authorization (`2026-12-17`), implemented standalone PyTorch package `nig_cwm/`, verified all Stage 0 mathematical/code unit checks and the 3-seed 2D synthetic stick-slip + hidden wall witness (`$0.00` cloud spend, zero external downloads) on branch `research/nig-cwm-kill-test`. **No cloud GPU, dataset/checkpoint download, or Stage 1 execution is authorized without explicit owner approval.**

- **Stage 0 verification summary ([report](experiments/NIG_CWM/stage0_report.md)):**
  - `tests/test_nig_cwm.py`: `9 passed` (Woodbury `< 1e-5` on `d=64, r=8` for `beta in {1.0, 0.95}`, zero-knob identity `0.0`, whitener stats, `vmap(jacfwd)` gradient flow, certificate monotonicity, witness gate). Existing E01 suite: `61 passed`.
  - 3-seed synthetic witness (`NIG-CWM` `10,308` params vs `ALPaCA` `10,464` params): `NIG-CWM` MSE `0.002585` vs `ALPaCA` `0.010973` (`-76.4%`, 95% paired bootstrap CI `[0.007420, 0.009566]`) vs `Nominal` `0.011263` (`-77.1%`); Factor 2 OOD AUROC `1.000` (vs `ALPaCA` `0.500`); bounded `max ||J_k||_F = 5.48`, zero NaNs.
- **Stage 1 GCP estimate & prerequisite ([component registry](component_registry.md)):**
  - Headless Compute Engine `smolwam-l4` (`us-central1`, 24 GPU-h max, 1.0 GiB egress, `1.35x` overhead): **`$23.51` gross estimate** (within `<= 24 GPU-h` and `<= $30 USD` cap). Do not retry standalone Batch G4 Spot.
  - `SadmanPinon/lememoire` (`120bf9c4`) remains unpublished (project page only as of 17 Dec 2026); Stage 1 requires owner confirmation on matched-capacity reimplementation of `R(M) -> e_hat` and safe `LeWM` checkpoint loading (`weights_only=False` caveat).

## Preserved GCP & archive baseline (unchanged)

- **Frozen GCP & archive baseline:** Least-privilege `psl-workflows` IAM, live-qualified Cloud Workflows supervision (`000005-e62`), closed Batch CPU qualification (`1216c`/`1216b`), verified Google Drive archives (`13,302` files / `43.766 GiB` + `41`-file `qualification-2026-12-17` bundle; LaCie/local untouched), and pinned runtime images/inputs remain preserved (`0` active cloud resources).
- **G4 status:** Batch G4 Spot remains unverified due to `ZONE_RESOURCE_POOL_EXHAUSTED`, not software failure; headless Compute Engine (`cos-125-19216-903-17`, `plan.py dev`) remains the qualified GPU fallback.

## Time-sensitive decisions (preserved from PR #18)

1. **18 December 06:00 UTC · ContactWorld registry.** **Recommendation:** approve a bounded 14-day retention extension (to **1 January 2027 06:00 UTC**, ~US$0.44 gross at existing $0.95/mo upper estimate) rather than rushing an `immutableTags` toggle window. Preserve `smolwam` and `taco`.
2. **30 December 11:51 UTC · TaCo retention.** **Recommendation:** extend retention of pinned `taco@sha256:34cc70...`, `inputs.tar#1797421845041317`, and `bundle04.tar.gz#1797429822679277` (review again 28 December).
3. Review stacked Draft PRs #16, #17, #18, and the new Stage 0 Draft PR (`research/nig-cwm-kill-test`) without merging.
4. **Pending owner gate:** Explicit authorization required before booting Stage 1 (`smolwam-l4`, `<= 24 GPU-h`, `<= $30 USD`), downloading `LeWM` PushT assets, or running frozen PushT kill-test experiments. Closed investigations (E01, WM01, OC01, LP01/02, JW01, P1, P2-A, SmolWAM branching, ContactWorld Q1, Route B, AnyGoal) and sealed splits (E01, P2-A, AnyGoal) remain closed/sealed.
