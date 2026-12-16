# Cloud Batch GPU qualification plan · 16 December 2026

**Status: Prepared and locally validated. Live GPU allocation held behind separate owner budget approval.**

CPU qualification (`psl-batch-probe-1216a`/`1216c`/`1216b`) passed and closed
([CPU record](BATCH_QUALIFICATION.md)). Do not repeat CPU fixtures. This
document defines the bounded non-stepping GPU qualification path using existing
pinned runtime artifacts and zero-command preflight checks.

## Target profiles and compatibility matrix

| Profile | Machine / GPU | Region / zones | Disk | Runtime & graphics gate |
|---|---|---|---|---|
| `taco-g4` | `g4-standard-48` (`1x RTX PRO 6000 96 GB`, `SPOT`) | `us-central1` (`b`, `c`, `f`) | `hyperdisk-balanced` 200 GB (3000 IOPS, 140 MB/s) | Pinned `taco@sha256:34cc70...`, NVIDIA `580.178.04`, `/etc/cdi/nvidia.yaml`, hardware Vulkan (`VK_KHR_ray_tracing_pipeline`), Isaac Sim compatibility check, PyTorch/JAX CUDA, `bash research/platforms/taco/guest.sh preflight` (`TACO_NONSTEPPING=1`). |
| `smolwam-l4` | `g2-standard-4` (`1x L4 24 GB`, `STANDARD` or `SPOT`) | `us-central1` (`b`, `c`, `f`); regional alternatives (`europe-west1`, `us-east4`) require re-quoting GCS transfer & subnet availability | `pd-balanced` 100 GB | Pinned `smolwam@sha256:d8b5b9...`, NVIDIA `580.126.09`, EGL offscreen rendering, PyTorch CUDA + `bf16` check, no episode rollouts (`PSL_QUALIFICATION_ONLY=1`). |

## Batch OS, driver and container boundary

- **Host OS & drivers:** Batch defaults to `batch-cos-stable` for container-only jobs. Direct `installGpuDrivers` in Batch does not guarantee pinned `580.178.04` / CDI (`/etc/cdi/nvidia.yaml`) or `VK_KHR_ray_tracing_pipeline` availability inside isolated containers.
- **Recommended route:** Render a versioned GCE instance template (`python3 plan.py template taco-g4 psl-tmpl-taco-g4-v1`) using the proven `cos-125-19216-903-17` image, `dev_startup.sh` driver/CDI setup, `GVNIC`, private subnet `psl-p1-iowa` (`no-address`), `psl-worker` service account and auto-delete disk, then pass `--template psl-tmpl-taco-g4-v1` to `batch_g4.py`.
- **Private networking & identity:** `psl-p1-vpc` / `psl-p1-iowa` (`noExternalIpAddress: true`, Private Google Access enabled), worker `psl-worker@predictive-state-learning.iam.gserviceaccount.com` (`roles/batch.agentReporter`, `roles/logging.logWriter`, exact-object bucket IAM).
- **Exact-generation inputs & pinned digests:** `taco` reuses `inputs.tar#1797421845041317` (SHA-256 `d36b708d...`) and `taco@sha256:34cc70014a52b799c10732e515ea7c2c79d7a448f3d2bc912e987ba0ba3adaad` (valid through `2026-12-30T11:51:00Z`). Do not rebuild images or re-download datasets.
- **Bounded execution & cancellation reserve:** `maxRetryCount: 0`, `maxRunDuration` 600 s (`180–900 s`), plus at least **240 s** teardown reserve (grounded in the measured 165.42 s cancellation-to-terminal latency on `1216b`) and independent post-terminal VM/disk inventory checks.

## Local validation and cost estimates (zero credit offset)

- `batch_g4.py` renders both `taco-g4` and `smolwam-l4` specs (inline policy or `--template`), tested offline in `test_workflow.py` (`test_g4_batch_preflight_spec`, `test_g4_and_l4_batch_specs`).
- `python3 plan.py cost <profile> <minutes>` computes list-rate gross estimates (must be repriced against live console/SKUs immediately before owner approval):
  - **`taco-g4` (15-min window, Iowa Spot):** ~US$0.4500 VM + ~US$0.0097 Hyperdisk = US$0.4597 subtotal → **US$0.6206 estimated gross** (1.35x overhead, zero egress).
  - **`smolwam-l4` (15-min window, Iowa on-demand):** ~US$0.1767 VM + ~US$0.0035 pd-balanced = US$0.1802 subtotal → **US$0.2432 estimated gross** (1.35x overhead, zero egress).

## Bounded live qualification proposal (unapproved)

1. Reprice `g4-standard-48` Spot (or `g2-standard-4`) in `us-central1` via `plan.py cost` and live quota checks.
2. Obtain explicit owner budget approval for **one** bounded 15-minute non-stepping `taco-g4` preflight run (`TACO_NONSTEPPING=1`, zero scientific commands) + optional cancellation check.
3. Submit once, enforce the wall-clock deadline + 240 s teardown reserve, verify preflight outputs and empty VM/disk/MIG/template inventories, and record the attempt in JSONL via `ledger.py`.
