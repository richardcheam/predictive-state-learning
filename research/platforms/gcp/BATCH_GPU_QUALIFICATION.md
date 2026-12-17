# Cloud Batch GPU qualification plan · 17 December 2026

**Status: Prepared, review-fixed and locally validated; live `taco-g4` preflight held cleanly behind the Cloud Workflows supervision gate (`$0.00` spent).**

CPU qualification (`psl-batch-probe-1216a`/`1216c`/`1216b`) passed and closed
([CPU record](BATCH_QUALIFICATION.md)). Do not repeat CPU fixtures. This
document defines the bounded non-stepping GPU qualification path using existing
pinned runtime artifacts and zero-command preflight checks.

## Target profiles and compatibility matrix

| Profile | Machine / GPU | Region / zones | Disk | Runtime & graphics gate |
|---|---|---|---|---|
| `taco-g4` | `g4-standard-48` (`1x RTX PRO 6000 96 GB`, `SPOT`) | `us-central1` (`b`, `c`, `f`) | `hyperdisk-balanced` 200 GB (3000 IOPS, 140 MB/s) | Pinned `taco@sha256:34cc70...`, NVIDIA `580.178.04`, `/etc/cdi/nvidia.yaml`, hardware Vulkan (`VK_KHR_ray_tracing_pipeline`), Isaac Sim compatibility check, PyTorch/JAX CUDA, `bash /code/guest.sh preflight` (`TACO_NONSTEPPING=1`). |
| `smolwam-l4` | `g2-standard-4` (`1x L4 24 GB`, `STANDARD` or `SPOT`) | `us-central1` (`b`, `c`, `f`); regional alternatives (`europe-west1`, `us-east4`) require re-quoting GCS transfer & subnet availability | `pd-balanced` 100 GB | Pinned `smolwam@sha256:d8b5b9...`, NVIDIA `580.126.09`, EGL offscreen rendering, PyTorch CUDA + `bf16` check, no episode rollouts (`PSL_QUALIFICATION_ONLY=1`). |

## Batch OS, driver and container contract (fixed 17 December 2026)

Because `taco@sha256:34cc70...` contains only the frozen simulator/VLA stacks
(`/opt/Taco`, `/opt/T2-VLA`, `/opt/IsaacLab`, `/opt/sim`) and NOT the runtime
scripts or inputs, `batch_g4.py` now renders a 3-runnable task spec matching
`research/platforms/taco/{worker.py,guest.sh}`:

1. **`stage-inputs`** (pinned `google-cloud-cli@sha256:558671...`, `SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt`): downloads exact-generation `bundle04.tar.gz#1797429822679277` (17,512 B, SHA-256 `1afc45eb...`) and `inputs.tar#1797421845041317` (12,759,736,320 B, SHA-256 `d36b708d...`) via `object_storage.py`, verifies both SHA-256 digests, and extracts into `/var/lib/psl-<run>/{code,inputs,out}`.
2. **`taco-preflight`** (pinned `taco@sha256:34cc70...`, `--runtime=nvidia --network=none --hostname=localhost --security-opt=no-new-privileges --cap-drop=ALL --shm-size=8g`): mounts `/var/lib/nvidia/bin:/opt/nvidia-bin:ro`, `/var/lib/nvidia/lib64:/opt/driver:ro`, `/code:ro`, `/inputs:ro`, and `/out`, and executes `/bin/bash /code/guest.sh preflight` with `TACO_NONSTEPPING=1` and `PSL_QUALIFICATION_ONLY=1`.
3. **`publish-receipt`** (`alwaysRun: true`, pinned `google-cloud-cli`, `SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt`): archives `/out` into `preflight.tar.gz`, computes SHA-256, and uploads `preflight.tar.gz` + `receipt.json` (`ifGenerationMatch=0`) to `gs://predictive-state-learning-p1-artifacts/runs/<run>/`.

Additional runtime requirements:
- **Host OS & drivers:** Batch defaults to `batch-cos-stable` for container-only jobs. Direct `installGpuDrivers` in Batch does not guarantee pinned `580.178.04` / CDI (`/etc/cdi/nvidia.yaml`) or `VK_KHR_ray_tracing_pipeline` availability inside isolated containers. Use a versioned GCE instance template (`python3 plan.py template taco-g4 psl-tmpl-taco-g4-v1`) on `cos-125-19216-903-17` with `dev_startup.sh` driver/CDI setup and pass `--template psl-tmpl-taco-g4-v1` to `batch_g4.py`.
- **Private networking & identity:** `psl-p1-vpc` / `psl-p1-iowa` (`noExternalIpAddress: true`, Private Google Access enabled), worker `psl-worker@predictive-state-learning.iam.gserviceaccount.com`.
- **Exact-generation inputs & pinned digests:** Verified live via `python3 plan.py artifact taco --check-remote` on 17 December 2026 (valid through `2026-12-30T11:51:00Z`).
- **Bounded execution & cancellation reserve:** `maxRetryCount: 0`, `maxRunDuration` 600 s (`180–900 s`), plus at least **240 s** teardown reserve (grounded in the measured 165.42 s cancellation-to-terminal latency on `1216b`) and independent post-terminal VM/disk inventory checks.

## Local validation, quotas and repriced estimates (zero credit offset)

- Live `us-central1` quota check (`gcloud compute regions describe us-central1`): `INSTANCES=24`, `CPUS=200`, `NVIDIA_L4_GPUS=1`, `PREEMPTIBLE_NVIDIA_L4_GPUS=1` (`0.0` usage across all metrics; zero active instances/disks/MIGs/templates/Batch jobs). Spot `g4-standard-48` admission in `us-central1-{b,c,f}` remains subject to zone capacity at submit time.
- Repriced via `python3 plan.py cost <profile> <minutes>` on 17 December 2026:
  - **`taco-g4` (15-min window, Iowa Spot):** US$0.4500 VM + US$0.0097 Hyperdisk = US$0.459722 subtotal → **US$0.6206 estimated gross** (1.35x overhead, zero egress). Within the US$2.00 qualification ceiling.
  - **`smolwam-l4` (15-min window, Iowa on-demand):** US$0.1767 VM + US$0.0035 pd-balanced = US$0.1802 subtotal → **US$0.2432 estimated gross** (1.35x overhead, zero egress; not authorized).

## Gate disposition (17 December 2026)

Under the 17 December qualification sequence, live G4 Batch preflight is
strictly gated behind Cloud Workflows Batch supervision passing. Because live
Workflows → Batch submission (`jobs.create`) failed closed with `403
PERMISSION_DENIED` on `psl-worker` and no IAM expansion was authorized
([Workflows record](WORKFLOWS_QUALIFICATION.md)), G4 Batch preflight was held
cleanly without bypassing the gate (`$0.00` spent of the US$2.00 cap). Unblock
by either (a) authorizing a least-privilege Workflows SA + synthetic CPU
supervision runs first, or (b) separately authorizing direct operator `gcloud
batch jobs submit` using `batch_g4.py` + `plan.py template`.
