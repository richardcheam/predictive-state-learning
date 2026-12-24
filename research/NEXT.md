# Next action · 24 December 2026

**OmniPro Streaming Proactive Autopsy complete (Draft PR on `research/omnipro-streaming-autopsy`).**
Zero active cloud compute (`0` instances, `0` disks, ONLY `psl-p1-iowa` in `psl-p1-vpc`).
Full evidence in [OMNIPRO_AUTOPSY report](experiments/OMNIPRO_AUTOPSY/report.md) and
[GCS receipts](experiments/OMNIPRO_AUTOPSY/gcs_artifacts.json):
- `OneStreamer-4B` (`PHCM`) achieves `11.1%` raw Joint F1 on visual `B1+B2` (`4.4%` at `180s+`, `ContAcc 2/10 = 20.0%`) with `84.6%` false-alarm emissions, `0.000 </Summary>/min`, and `66.7%` failure even when the GT keyword is present in `PHCM`. A zero-GPU `6s` refractory cooldown (`F1_cd6s`) lifts `B1+B2` to **`15.6%` Joint F1 (`34.1%` Time F1, `45.6%` ContAcc, `59.4%` Time R; `180s+` ContAcc unchanged at `2/10 = 20.0%`)**, establishing the **mandatory baseline** (`OneStreamer-4B + F1_cd6s`) for any future Stage 2 proposal.
- **Closed / Falsified Mechanisms (PR #21):** Unconditioned causal `V-JEPA 2.1` predictive surprise (`0.5197` AUROC on `B1+B2`, `0.5100` on `OneStreamer` misses, `0.5126` GT vs false-alarm), `V-JEPA 2.1` shift, `Audio-JEPA` shift (`0.5645` on `B3`; `0.5762` on `B2` marked underpowered small-sample anomaly, `n_v=10`), `F1` cooldown, `F2` monotonicity (`0/154` filtered), and `F3` `PHCM`-keyword abstention (`-4.6` to `-4.9 pp`) are explicitly **FALSIFIED / CLOSED**.
- **Stage 2 `QC-FSV` (PR #22, merged) & `QC-NRG` (`psl-qc-nrg-01`, Draft PR #24):**
  - `QC-FSV` (`0.167 GPU-h` / `$0.1784` gross) was **KILLED** at `16/34` (`EARLY_STOP_TIME_R_COLLAPSE`: `-15.6 pp` `Time R`).
  - `QC-NRG` (non-retracting re-grounding + external-timestamp ledger, `34/34` `B1+B2`, `0.192 GPU-h` / `$0.1946` computed gross, strictly `us-central1-a`, `$0.00` egress, `0` leaked GCP resources, `21/21` local tests) passed `16`-video early-stop (`+5` `tp_content`), preserved `Δ Time R == 0.0 pp` (`57/96 = 59.4%`), doubled `180s+` `tp_content` (`2/10 -> 4/10`, `40.0%`), and lifted `B1+B2` `Joint F1` **`15.6% -> 20.4%` (`+4.8 pp`)** (`B1+B2` counting `6.1% -> 15.2%`), **but is strictly `KILLED`** because its 95% paired `Δ Joint F1` CI `[-0.63 pp, +11.11 pp]` crossed `0` by `0.63 pp` (zero post-hoc tuning). Parse/fallback audit (`24/192 = 12.5%` non-strict JSON: `23` `explicit_target_grounding` prose, `1` `dedup_counting`) confirmed `7/7` counting fixes were strict JSON and `180s+` fixes were `1` strict JSON (`x08xZ_FT_mI`) + `1` prose-fallback (`PnU1PlgQaUY`). Draft PR #24 is ready for exact-head merge as a closed `KILL` record; keep edge/sim-to-real (`INTACT-Zero`) and biology-JEPA transfer parked outside.
- Option 1 Microscope top-up (`-07` + `-08`, strictly `us-central1-a`, `$0.00` egress): `0.472 GPU-h` / `$0.4703` computed gross (within `<= 0.50 GPU-h` / `<= $0.80` cap). Cumulative Stage 1: `2.96 GPU-h` / `$2.9027` computed gross.
- **No new training, method, or cloud spend is authorized.** Await explicit owner direction.

**Infrastructure freeze · research transition.** The dedicated MLOps
development phase is **closed**; the next substantive assignment comes from the
scientific research workstream. The [quick start](platforms/gcp/QUICKSTART.md)
consolidates agent-independent development (`plan.py`), live artifact and
bundle verification (`plan.py artifact taco --check-remote`), cost estimation
(`plan.py cost`), least-privilege IAM ([IAM.md](platforms/gcp/IAM.md)), Batch
GPU preflight specs (`batch_g4.py`, [GPU record](platforms/gcp/BATCH_GPU_QUALIFICATION.md)),
Cloud Workflows supervision (`workflows_batch_supervisor.yaml`,
[Workflows record](platforms/gcp/WORKFLOWS_QUALIFICATION.md)), read-only
readiness checks (`check_readiness.py --strict`), and Google Drive archival
(`archive.py`).
- **Frozen GCP & archive baseline (preserve as-is):** Least-privilege
  `psl-workflows` IAM (`roles/batch.jobsEditor`, `roles/logging.logWriter`,
  `psl-worker`-only `roles/iam.serviceAccountUser`, conditional
  `runs/*/receipt.json` `roles/storage.objectViewer`; zero keys), live-qualified
  Cloud Workflows supervision (`000005-e62`), closed Batch CPU qualification
  (`1216c`/`1216b`), verified Google Drive archives (`13,302` files /
  `43.766 GiB` + `41`-file `qualification-2026-12-17` bundle; LaCie/local
  untouched), and pinned runtime images/inputs remain preserved. `check_readiness.py --strict`
  verified empty live compute/Batch/Workflows inventories (`0` active instances,
  disks, MIGs, templates, Batch jobs, pending ops, Workflows).
- **G4 status, qualified fallback & deferrals:** Batch G4 runtime compatibility
  is recorded as **unverified due to live `g4-standard-48` Spot capacity stockout
  (`ZONE_RESOURCE_POOL_EXHAUSTED` in `us-central1-{b,c,f}`), not software failure**
  (`$0.00` VM spend, `0` leaked resources). Do **not** repeat G4 qualification
  solely to complete an infrastructure checklist. Headless Compute Engine
  (`cos-125-19216-903-17`, `plan.py dev`) remains preserved as the qualified GPU
  fallback; interactive OS Login (`104500187873672029196`) and further
  infrastructure integrations remain deferred.
- **Standing rule for future authorized GPU workloads:** Future infrastructure
  work must arise from a concrete scientific requirement; when GPU execution is
  authorized, perform the necessary non-stepping qualification immediately
  before scientific execution, reuse existing artifacts, and autonomously
  resolve routine capacity and engineering issues within the approved budget.

**TaCo deployment complete. P3 unselected.** Both original Vitasoy tasks passed
the native criterion, 285 commands total. Independent artifact recovery and
compute cleanup verified. Use the [result](platforms/taco/result.md) and
[offline inventory](platforms/taco/evidence_inventory.md). No repeat.

## Time-sensitive decisions

1. **1 January 2027 06:00 UTC · ContactWorld registry** (owner-approved 14-day extension recorded 18 Dec). Live tagged digest remains in the shared immutable repository. Preserve `smolwam` and `taco`.
2. **30 December 11:51 UTC · TaCo retention.** **Recommendation:** extend
   retention of pinned `taco@sha256:34cc70...`, `inputs.tar#1797421845041317`,
   and `bundle04.tar.gz#1797429822679277` through active P3 prototyping (review
   again 28 December) so GCE/Batch GPU work avoids rebuild/restage cost. Keep
   Google Drive (`lacie/runs/taco-vitasoy-01/`) and untouched LaCie intact.
3. **7 January 2027 00:00 UTC · OmniPro autopsy AR images.** Pinned `omnipro-autopsy` and `omnipro-autopsy-data` images in `us-central1-docker.pkg.dev/predictive-state-learning/psl-smolwam/` (~26 GiB) — schedule cleanup after Draft PR review. Note: local `rclone` OAuth token for `psl-gdrive:` expired (`invalid_grant`) and needs local operator refresh before next Drive upload.
4. Review draft PR #18, PR #19 (`NIG-CWM`, closed), PR #20 (`AP-WM`, closed), and the `OmniPro` autopsy Draft PR independently; never merge without explicit exact-head approval. #16 and #17 remain draft.

## Next research decision

Review the two TaCo demonstrations and existing evidence offline. Select a
consequential physical capability and establish behavioural relevance and
strong baseline headroom before proposing a new experiment. Use the
[strategy](strategy.md) and [component registry](component_registry.md).
P1, P2-A, SmolWAM branching, ContactWorld Q1, Route B and AnyGoal development
remain closed. The AnyGoal evaluation split and P2-A reviewer package stay sealed.

The [GCP execution-mode recommendation](platforms/gcp_execution_modes.md)
is accepted as direction for planning. Retain the current Compute Engine
path. Private interactive access depends on OS Login eligibility. Batch and
Workflows qualification require separate authorization. No new experiments,
training, allocation, migration, architectures, security changes or merges
are part of this handoff. See [HANDOFF.md](HANDOFF.md).
