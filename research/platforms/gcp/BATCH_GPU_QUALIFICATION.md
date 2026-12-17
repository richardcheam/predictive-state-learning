# Cloud Batch GPU qualification record · 17 December 2026

**Status: Infrastructure frozen. Batch G4 runtime compatibility is recorded as unverified due to capacity stockout (`ZONE_RESOURCE_POOL_EXHAUSTED`), not software failure. Do not repeat G4 qualification solely to complete the infrastructure checklist.**

CPU qualification (`psl-batch-probe-1216a`/`1216c`/`1216b`) and Cloud Workflows
supervision (`wfok01`/`wfcancel01`/`wfcancel02`) passed and closed
([CPU record](BATCH_QUALIFICATION.md), [Workflows record](WORKFLOWS_QUALIFICATION.md)).
Headless Compute Engine (`cos-125-19216-903-17`, `plan.py dev`) remains
preserved as the qualified GPU fallback. Future authorized GPU workloads must
run the required non-stepping qualification immediately before scientific
execution, reuse existing pinned artifacts, and resolve routine capacity and
engineering issues autonomously within the approved budget.

## Live `taco-g4` Batch preflight outcome (`psl-batch-g4-qual-01`)

- **Quotas & zone check before submit:** `gcloud compute accelerator-types list --filter="name=nvidia-rtx-pro-6000"` confirmed `nvidia-rtx-pro-6000` is offered in `us-central1-{b,c,f}`; `gcloud compute project-info describe` showed `GPUS_ALL_REGIONS=1.0` (`usage: 0.0`) and `gcloud compute regions describe us-central1` showed `0.0` usage across `INSTANCES`/`CPUS` (L4 regional quota is NOT evidence of G4 capacity). Repriced via `plan.py cost taco-g4 15` at US$0.6206 est. gross (US$0.8275 for 20 min).
- **Submitted spec (`psl-config-sha256` `b2cd4652103deb661f7420a992c2cba2f2ccb484000cab1bd4ac82abcd28668c`):** Rendered by `batch_g4.py` using existing pinned artifacts (`taco@sha256:34cc70...`, `inputs.tar#1797421845041317`, `bundle04.tar.gz#1797429822679277`), `installGpuDrivers: true`, private subnet `psl-p1-iowa` (`noExternalIpAddress: true`), `psl-worker` SA, `maxRetryCount: 0`, and non-stepping `TACO_NONSTEPPING=1` / `PSL_QUALIFICATION_ONLY=1` 3-runnable preflight pipeline (`stage-inputs`, `taco-preflight`, `alwaysRun` `publish-receipt`).
- **Observed execution (`5bbd6abc-7732-4b3f-9e3f-23c2904c89d2`):**
  - Submitted `08:56:25.707Z` → `SCHEDULED` `08:56:30.714Z` (`uid: psl-batch-g4-qual-dc141e09-5a7a-4c2f00`).
  - Compute Audit Logs recorded `ZONE_RESOURCE_POOL_EXHAUSTED` (`state: STOCKOUT`, `"A g4-standard-48 VM instance with 1 nvidia-rtx-pro-6000 accelerator(s) is currently unavailable in the us-central1-c zone"`, `zonesAvailable: ""`) across Batch's provisioning attempts (`08:56:52Z`–`09:01:12Z`).
  - At `09:01:35.960Z` (300 s `max_queue_seconds` cutoff), `psl-batch-supervisor-qual` automatically cancelled the job (`cancel_reason: "queue_deadline_exceeded"`), deleted both Batch-managed MIGs and instance templates (`09:01:41Z`–`09:02:03Z`), and confirmed `final_state: CANCELLED` at `09:02:13.227Z` (`37.27 s` teardown, `teardown_confirmed: true`, `runDuration: 0s`).
  - Stopped per qualification rules after single attempt (zero repeated GPU allocations, zero L4 allocations, zero image rebuilds). Deleted `psl-batch-g4-qual-01` and `psl-batch-supervisor-qual`; `check_readiness.py --strict` confirmed empty inventory (`0` active instances/disks/MIGs/templates/Batch jobs/pending ops/Workflows).
- **Evidence & runtime checks still unexecuted:** Because no VM started (`runDuration: 0s`), NVIDIA `batch-cos` driver `580.x` exposure, hardware Vulkan (`VK_KHR_ray_tracing_pipeline`), Isaac Sim compatibility, PyTorch/JAX CUDA, and `/code/guest.sh preflight` non-stepping sensor checks remain qualified on Compute Engine COS (`cos-125-19216-903-17`) and **unverified inside Batch**.
- **Owner options for G4 when Spot is stocked out:** Either retry `psl-batch-g4-qual-01` in a `us-central1` zone window with Spot availability, or authorize a bounded on-demand (`STANDARD`) `g4-standard-48` allocation / GCE `plan.py dev` session (~US$2.50–$4.50/hr list, requote via live SKUs before approval).

## Target profiles and compatibility matrix

| Profile | Machine / GPU | Region / zones | Disk | Runtime & graphics gate |
|---|---|---|---|---|
| `taco-g4` | `g4-standard-48` (`1x RTX PRO 6000 96 GB`, `SPOT`) | `us-central1` (`b`, `c`, `f`) | `hyperdisk-balanced` 200 GB (3000 IOPS, 140 MB/s) | Pinned `taco@sha256:34cc70...`, NVIDIA `580.178.04` / `batch-cos` `installGpuDrivers: true`, hardware Vulkan (`VK_KHR_ray_tracing_pipeline`), Isaac Sim compatibility check, PyTorch/JAX CUDA, `bash /code/guest.sh preflight` (`TACO_NONSTEPPING=1`). |
| `smolwam-l4` | `g2-standard-4` (`1x L4 24 GB`, `STANDARD` or `SPOT`) | `us-central1` (`b`, `c`, `f`); regional alternatives require subnet & transfer re-quote | `pd-balanced` 100 GB | Pinned `smolwam@sha256:d8b5b9...`, NVIDIA `580.126.09`, EGL offscreen rendering, PyTorch CUDA + `bf16` check, no episode rollouts (`PSL_QUALIFICATION_ONLY=1`). |
