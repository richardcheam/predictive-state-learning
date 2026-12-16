# Cloud Workflows Batch supervision plan · 16 December 2026

**Status: Draft / locally validated. `workflows.googleapis.com` remains disabled and un-deployed.**

Direct Compute Engine supervision (`supervise_gce.py` / `launchd`) remains the
qualified fallback. This template (`workflows_batch_supervisor.yaml`) replaces
interactive operator presence only after Batch parity and separate owner
approval.

## Design and guarantees

- **Native connectors only:** Uses `googleapis.batch.v1.projects.locations.jobs.{create,get,cancel,delete}` and optional read-only `googleapis.storage.v1.objects.get` without custom polling servers.
- **Idempotent submission & duplicate prevention:** Calls `jobs.create` with `connector_params: {skip_polling: true}` and deterministic `job_id`. If `409 ALREADY_EXISTS` occurs (for example on retry after ambiguous timeout), it reconciles state via `jobs.get` rather than creating a second job.
- **No silent retries:** Fails immediately before submission if `job_body.taskGroups[0].taskSpec.maxRetryCount != 0`.
- **Separate queue and execution deadlines:**
  - `max_queue_seconds` (default `300`): cancels the job with `cancel_reason: "queue_deadline_exceeded"` if still `QUEUED` or `SCHEDULED`.
  - `max_wait_seconds` (default `900`): cancels with `cancel_reason: "execution_deadline_exceeded"` on wall-clock overrun.
- **Teardown reserve grounded in measured latency:** Reserves `teardown_reserve_seconds: 240` (default) after invoking `jobs.cancel`, accounting for the measured **165.42 s** cancellation-to-terminal duration (`287.23 s` admission-to-terminal) on `psl-batch-probe-1216b`.
- **Independent verification boundary:** Optional `receipt_bucket`/`receipt_object` check inspects GCS metadata only. Full byte download, SHA-256 verification and Compute VM/disk absence checks stay outside Workflows in deterministic operator tooling (`check_readiness.py`, `batch_fixture.py verify`).
- **Cross-agent takeover:** Returns `{job_id, job_uid, final_state, cancelled_by_deadline, cancel_reason, receipt_metadata, status_events, takeover_note}` and deletes only the Batch job record after capturing terminal status.

## Bounded live qualification proposal (unapproved)

1. Obtain separate owner approval to enable `workflows.googleapis.com` and deploy a least-privilege workflow service identity (`roles/workflows.invoker`, scoped Batch job submit/get/cancel/delete only).
2. Qualify with two synthetic CPU Batch fixtures (<US$0.05 total):
   - **Success path:** verifies `create` → `SUCCEEDED` → `receipt.json` metadata read → `delete`.
   - **Timeout/cancellation path:** verifies `max_wait_seconds` triggers `cancel`, waits within `teardown_reserve_seconds=240` for `CANCELLED`, preserves `statusEvents`, deletes the job record, and passes `check_readiness.py --strict`.
3. Only after both synthetic paths pass, wire Workflows supervision to approved Batch GPU runs.
