# Next action · 17 December 2026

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

1. **1 January 2027 06:00 UTC · ContactWorld registry.** Extended 14 days
   by owner approval on 18 Dec (~US$0.44 gross at existing $0.95/mo upper
   estimate) while preserving `smolwam` and `taco`. Do not purge before expiry
   without fresh owner instruction.
2. **30 December 11:51 UTC · TaCo retention.** **Recommendation:** extend
   retention of pinned `taco@sha256:34cc70...`, `inputs.tar#1797421845041317`,
   and `bundle04.tar.gz#1797429822679277` through active P3 prototyping (review
   again 28 December) so GCE/Batch GPU work avoids rebuild/restage cost. Keep
   Google Drive (`lacie/runs/taco-vitasoy-01/`) and untouched LaCie intact.
3. Review draft PR #18 and reconcile the [stack](HANDOFF.md#merge-sequence)
   only after separate exact-head approvals. #16 and #17 remain draft.

## Closed Choice 2 Probe (`AP_WM_PROBE`) · 18 December 2026

- Executed frozen Choice 2 **Fixed AP-WM Probe** on branch `research/ap-wm-probe` (isolated from PR #19 `NIG-CWM`) over `galilai-group/platonic-reasoner-physics @ 34197024`, `polymathic-ai/walrus @ f8fd578e`, and compact `The Well` test splits (`psl-ap-wm-probe-05`, `NVIDIA L4`, `exit=0`).
- **Pre-Registered Verdict: `KILL`.** Gate 2 failed (`ctx4 H=5` Spearman `rho = +0.017`, `95% CI [-0.600, +0.633]` vs `> +0.50`; clamping at `theta_true` nearly tripled `H=5` L1 error `0.0299 -> 0.0880`) and Gate 3 failed (clamped OOD AUROC `0.333` / `0.556` vs `1.000` raw Platonic cosine distance). Gate 1 cleared the discrete top-5 bar (`+30.08 pp`, `R^2 -103.78% -> -73.70%`) but degraded continuous linear embedding readout (`86.31% -> 61.99%`). See [AP_WM_PROBE report](experiments/AP_WM_PROBE/report.md).
- Cumulative L4 compute across runs `01`–`05` totaled `2.463 GPU-h` (`$2.40 USD` gross at `1.35x`, `<= $3.50` / `<= 3.0 GPU-h` cap). VM and temp subnet torn down cleanly; `check_readiness.py --strict` confirmed zero leaks. Do not re-tune or reopen `AP_WM_PROBE`.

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
