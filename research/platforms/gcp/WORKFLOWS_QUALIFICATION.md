# Cloud Workflows Batch supervision record · 17 December 2026

**Status: Live-qualified across policy guardrails, async disconnect recovery, duplicate config reconciliation, narrow receipt IAM, queue/execution deadline cancellation and interruption takeover using `psl-workflows`.**

Direct Compute Engine supervision (`supervise_gce.py` / `launchd`) remains the
qualified fallback alongside Cloud Batch supervised by
[workflows_batch_supervisor.yaml](workflows_batch_supervisor.yaml). See [IAM.md](IAM.md)
for the least-privilege `psl-workflows` permission boundary.

## Architecture and runtime fixes validated live

- **Non-blocking REST submission + authenticated `:cancel`:** Live testing showed Cloud Workflows' built-in `googleapis.batch.v1.projects.locations.jobs.create` connector blocks polling until job completion (bypassing deadline supervision) and `googleapis.batch.v1.projects.locations.jobs.cancel` does not exist in the connector catalog. `workflows_batch_supervisor.yaml` therefore uses Cloud Workflows' built-in authenticated `http.post` (`auth: {type: OAuth2}`) for both non-blocking job creation (`https://batch.googleapis.com/v1/${parent}/jobs?jobId=${job_id}`) and cancellation (`https://batch.googleapis.com/v1/${job_name}:cancel`), with native `googleapis.batch.v1.projects.locations.jobs.{get,delete}` for polling and post-terminal cleanup.
- **URL-encoded GCS receipt metadata check:** `googleapis.storage.v1.objects.get` requires `text.url_encode(receipt_object)` when `object` contains `/` folder paths.
- **Fail-closed workload policy guardrails (`validate_workload_policy`):** Rejects missing/mismatched 64-hex `psl-config-sha256` (encoded across `psl-config-sha256-0` + `psl-config-sha256-1` labels to respect GCP's 63-character label value limit), non-zero `maxRetryCount`, `taskCount != 1`, `parallelism != 1`, missing `noExternalIpAddress: true`, non-`psl-worker` worker SA, `max_queue_seconds > 600` or `max_wait_seconds > 1500`, and any machine type outside `["e2-standard-2", "g4-standard-48"]` or non-`psl-tmpl-*` template.
- **Config-aware `409` duplicate reconciliation (`verify_duplicate_config`):** On `409 ALREADY_EXISTS`, fetches the live Batch job via `jobs.get`, verifies `psl-config-sha256-0` + `psl-config-sha256-1` equals `args.config_sha256`, reconciles (`reconciled_duplicate: true`) if matched, or fails closed (`"Refusing duplicate job_id with mismatched config_sha256"`) if different.
- **Bounded teardown reserve:** `teardown_reserve_seconds` (default `240` s) is an initial polling reserve grounded in prior measurements (NOT a guaranteed provider bound); the supervisor reports `teardown_confirmed` explicitly and deletes the Batch job record only when `delete_on_terminal and teardown_confirmed`.

## Live qualification matrix (17 December 2026)

Temporary supervisor `psl-batch-supervisor-qual` (`us-central1`, revision `000005-e62`, SA `psl-workflows`, `--call-log-level=log-errors-only`, `workflows.googleapis.com` enabled via `operations/acat.p2-978415941548-378dab50-f569-47dd-a2af-cecdf3b49c64`):

| Check | Execution / Job ID | Outcome & verified evidence |
|---|---|---|
| Policy guard (retry + machineType) | `77ca4767-...`, `36ab62da-...` | Rejected `maxRetryCount: 1` (`0.86 s`) and `a2-highgpu-8g` (`0.09 s`) before Batch call (`$0.00`). |
| Async disconnect recovery + runnable + receipt + SHA-256 | `1087649d-...` / `psl-batch-probe-wfok01` (`uid: ...-31cb90dd-32c9-4d530`) | `SUCCEEDED` (`5.58 s` runDuration); `batch_fixture.py verify` independently confirmed `result.json#1797470970721138` SHA-256 `5bc7497c20de608f52bbabd0d8c996c74548718a693b79caf11ba2a91b4fb42b` via `receipt.json#1797470970935721`. |
| Duplicate `409` mismatch fail-closed | `b86aa9f3-...` | Raised `"Refusing duplicate job_id with mismatched config_sha256"` (`0.81 s`) without altering existing job. |
| Duplicate `409` match + `receipt.json` read | `e7bf63c3-...` | `reconciled_duplicate: true`, `final_state: SUCCEEDED`, returned `receipt.json` metadata (`size: 112`). |
| Narrow bucket IAM negative check + auto-delete | `0f753b56-...` | Reading `result.json` failed closed with `HTTP 403`; `delete_on_terminal: true` deleted Batch job (`delete_warning: ""`); 3 synthetic GCS objects deleted by `--if-generation-match`. |
| Supervisor interruption + operator takeover | `5c3ba5e2-...` / `psl-batch-probe-wfcancel01` (`uid: ...-a3654809-dd9f-4af50`) | Workflow `CANCELLED` after uploading `started.json#1797471287217974`; independent `gcloud batch jobs cancel` transitioned `01:37:04.788Z` → `CANCELLED` `01:39:12.984Z` (`128.20 s`), job deleted, `0` VMs/disks. |
| Non-blocking deadline cancellation | `5e394546-...` / `psl-batch-probe-wfcancel02` (`uid: ...-04277801-4425-44100`) | Moved past `create_batch_job` immediately (`reconciled_duplicate: false`); runnable uploaded `started.json#1797471563527569`; `execution_deadline_exceeded` triggered `:cancel` (`01:40:49.473Z` → `CANCELLED` `01:43:35.676Z`, `166.20 s` teardown, `teardown_confirmed: true`), auto-deleted job & synthetic GCS object cleaned up. |
| Queue deadline cancellation (G4 stockout) | `5bbd6abc-...` / `psl-batch-g4-qual-01` (`uid: ...-dc141e09-5a7a-4c2f00`) | `queue_deadline_exceeded` fired at `300 s` (`09:01:35.960Z` → `CANCELLED` `09:02:13.227Z`, `37.27 s` queue teardown, `teardown_confirmed: true`, `0` MIGs/templates left behind). |

Temporary workflow `psl-batch-supervisor-qual` was deleted
(`operation-1797498200667-662d0a9bc3387-1f70dd4b-e8a10ba9`), and
`check_readiness.py --strict` passed with `0` active resources across all
inventories. Evidence preserved under `/tmp/psl-workflows-qual-live/` and
archived to `psl-gdrive:predictive-state-learning/evidence/qualification-2026-12-17/workflows/`.
