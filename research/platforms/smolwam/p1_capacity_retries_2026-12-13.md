# P1 bounded capacity retries · 2026-12-13

**Verdict: blocked before live preflight.** Richard allowed at most six capacity-only creation requests. Three were used, sequentially. Every selected zone advertised `g2-standard-4`. Rechecked the same staged input generations, CRCs, image digest and Private Google Access. The original US$3.0549 all-in projection remained within the US$5-equivalent gross ceiling.

| Request | Zone | Outcome |
| --- | --- | --- |
| 1 | `us-central1-b` | `ZONE_RESOURCE_POOL_EXHAUSTED_WITH_DETAILS`, stockout. No instance, disk, address or snapshot remained. |
| 2 | `us-central1-c` | `ZONE_RESOURCE_POOL_EXHAUSTED_WITH_DETAILS`, stockout. No instance, disk, address or snapshot remained. |
| 3 | `us-central1-a` | One private on-demand L4 allocated. Capacity retries ended immediately. |

The initial local classifier accepted only the earlier undetailed capacity code. Confirmed the documented detailed variant, checked the terminal operation and empty resource inventory, then proceeded to c within the owner's limit. The rejection in c was followed by a 60-second backoff. At allocation, independently verified the absolute provider DELETE setting, no restart, auto-delete boot disk, required OS Login, dedicated subnet and no external address. [Compute Engine capacity errors](https://docs.cloud.google.com/compute/docs/troubleshooting/troubleshooting-resource-availability)

## Bootstrap result

COS loaded NVIDIA driver 580.178.04. Cloud Logging records bootstrap start at 09:34:59 UTC and verified staged input hashes at 09:39:44 UTC. The frozen research image was pulled. The supervisor stopped at 09:39:46 UTC while uploading its **planned** manifest, before running the live CUDA/EGL/model preflight. The Cloud CLI interpreted the named upload destination by attempting a bucket `storage.objects.list`. The worker has scoped object read/create grants. It lacks bucket-wide listing permission, and the same CLI requirement caused the failure-log upload to fail. The guest-agent Cloud Logging stream preserved the traceback. The release gate stayed closed. Zero episodes ran and all 12 are unattempted. No demonstration, trajectory, forecast, metrics, or receipt existed to recover.

Deleted the VM as soon as the terminal failure and available evidence were recorded. The deletion operation completed at 09:41:46 UTC. Direct VM and boot-disk lookups returned not found, and independent project lists showed zero VMs, disks, addresses or snapshots. No further creation request was made. No IAM, image, inputs or scientific protocol changes occurred. A targeted repair for separate approval is to use exact-object insertion and generation-qualified reads against the Storage API, preserving create-only conditions and object-prefix IAM, then verify the worker's real access with a scoped proof before another P1 attempt.

## Evidence and cost

LaCie archive `/Volumes/LaCie/Research/predictive-state-learning/runs/psl-p1-smoke-20261213/evidence/` contains every create attempt, cleanup checks, guest and application logs, deleted resource evidence, case manifest, input pins and a SHA-256 evidence inventory. No runtime bundle was published.

Conservative VM-plus-disk estimate from VM start through completed deletion is **about US$0.088** for 438.206 seconds. Previous builds remain **US$0.11470** estimated gross compute, for approximately **US$0.202** combined elapsed compute/disk, before ancillary charges and ongoing storage. Existing staged inputs and image retention add approximately **US$0.508/month** at public gross rates. Actual billed amounts are unverified. No promotional offset assumed.
