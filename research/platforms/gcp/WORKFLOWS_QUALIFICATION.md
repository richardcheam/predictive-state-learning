# Cloud Workflows Batch supervision record · 17 December 2026

**Status: Live YAML compilation, deployment, retry-guard and IAM-boundary verified (`workflows.googleapis.com` enabled); live Batch supervision blocked on missing Workflow SA IAM (`$0.00` spent).**

Direct Compute Engine supervision (`supervise_gce.py` / `launchd`) remains the
qualified fallback. [workflows_batch_supervisor.yaml](workflows_batch_supervisor.yaml)
replaces interactive operator presence only after Workflow SA IAM provisioning
and passing the bounded live synthetic CPU supervision fixtures.

## Design and fixes validated live (17 December 2026)

- **Native connectors + authenticated HTTP cancel:** Uses `googleapis.batch.v1.projects.locations.jobs.{create,get,delete}` and optional read-only `googleapis.storage.v1.objects.get`. Live `gcloud workflows deploy` proved the Cloud Workflows `googleapis.batch.v1` connector omits `jobs.cancel` (`subworkflow 'googleapis.batch.v1.projects.locations.jobs.cancel' not found`), so `cancel_batch_job` uses Cloud Workflows' built-in authenticated `http.post` against `https://batch.googleapis.com/v1/${job_name}:cancel` (`auth: {type: OAuth2}`, `body: {}`), which is non-blocking before polling terminal state.
- **Compiler & syntax review fixes resolved:** Removed illegal sibling `assign:` blocks inside Cloud Workflows `switch` branches (replaced with `set_queue_deadline_reason` / `set_exec_deadline_reason`), wrapped connector calls cleanly in `try.steps`, and removed invalid `connector_params`.
- **Idempotent submission & fail-closed guards:** Enforces `default(map.get(job_body.taskGroups[0].taskSpec, "maxRetryCount"), -1) != 0` before submission (rejecting omitted or non-zero retry counts). Reconciles `409 ALREADY_EXISTS` on `jobs.create` via `jobs.get` and raises all other errors (`403`, `400`, etc.) via `raise_submit_error`.
- **Separate queue and execution deadlines + terminal delete guard:**
  - `max_queue_seconds` (default `300`): cancels with `cancel_reason: "queue_deadline_exceeded"` if still `QUEUED` or `SCHEDULED`.
  - `max_wait_seconds` (default `900`): cancels with `cancel_reason: "execution_deadline_exceeded"` on wall-clock overrun.
  - `teardown_reserve_seconds` (default `240`): grounded in the measured **165.42 s** cancellation-to-terminal latency (`287.23 s` admission-to-terminal) on `psl-batch-probe-1216b`.
  - `delete_on_terminal` (default `true`): deletes the Batch job record only when `final_state in ["SUCCEEDED", "FAILED", "CANCELLED"]` and returns `delete_warning` safely if deletion fails.
- **Independent verification boundary:** Optional `receipt_bucket`/`receipt_object` inspects GCS metadata only; byte download, SHA-256 verification and Compute VM/disk/workflow absence checks stay external in `check_readiness.py` and `batch_fixture.py verify`.

## Live synthetic qualification evidence (`$0.00` spent)

Evidence transcripts preserved locally outside Git under `/tmp/psl-workflows-qual/`:

1. **Authorized API activation:** Enabled `workflows.googleapis.com` (`operations/acat.p2-978415941548-378dab50-f569-47dd-a2af-cecdf3b49c64`, 2026-12-17 UTC). No IAM grants or organization-policy changes made.
2. **Live server-side compilation & deployment (`workflow.json`):** Deployed `psl-batch-supervisor-qual` (`us-central1`, revision `000001-b97`, `--service-account=psl-worker@predictive-state-learning.iam.gserviceaccount.com`) → `state: ACTIVE`.
3. **Execution #1 — Retry-guard fail-closed test (`exec_guard.json`):** Execution `19ed8c18-01ef-400e-b720-e0d2c81715f9` (`0.057 s`) rejected `maxRetryCount: 1` in `validate_no_retry` with `"Refusing Batch job with non-zero maxRetryCount"` before any Batch API call.
4. **Execution #2 — Live IAM boundary test (`exec_permcheck.json`):** Execution `397c6c02-0685-485a-b737-8fb02fe47c8c` (`0.326 s`) with `maxRetryCount: 0` reached `googleapis.batch.v1.projects.locations.jobs.create` and failed closed at `raise_submit_error` with HTTP `403 PERMISSION_DENIED` (`Permission 'batch.jobs.create' denied` on `psl-worker`; `0` Batch jobs created).
5. **Teardown & empty inventory verification:** Deleted `psl-batch-supervisor-qual` (`operation-1797466214368-662c937340515-b232b753-ea58d088`) and verified `python3 check_readiness.py --strict` returned `"passed": true` with `0` instances, `0` disks, `0` MIGs, `0` templates, `0` Batch jobs, `0` pending Compute ops, and `0` workflows.

## Remaining unblock to complete live Batch supervision

Under the zero-IAM-expansion boundary (`psl-worker` holds only `roles/batch.agentReporter` and `roles/logging.logWriter`; `978415941548-compute` holds zero project roles), live Batch `jobs.{create,get,cancel,delete}` via Workflows is blocked until the owner authorizes:

1. Creating/designating a least-privilege workflow service account (e.g., `psl-workflows@predictive-state-learning.iam.gserviceaccount.com`) with `roles/batch.jobsEditor`, `roles/logging.logWriter`, `roles/iam.serviceAccountUser` on `psl-worker@predictive-state-learning.iam.gserviceaccount.com`, and bucket-scoped `roles/storage.objectViewer` (`gs://predictive-state-learning-p1-artifacts`).
2. Re-running the two synthetic CPU Batch supervision fixtures (<US$0.05 total):
   - **Success path:** `create` → `SUCCEEDED` → `receipt.json` metadata check → `delete`.
   - **Timeout/cancellation path:** `max_wait_seconds` triggers `http.post` `:cancel`, waits within `teardown_reserve_seconds=240` for `CANCELLED`, preserves `statusEvents`, deletes the job record, and passes `check_readiness.py --strict`.
3. Only after both synthetic paths pass, wiring Workflows supervision to approved Batch GPU runs (or separately authorizing direct operator Batch submission without Workflows).
