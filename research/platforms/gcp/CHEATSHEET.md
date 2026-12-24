# PSL Manual Operator CLI Cheatsheet · 17 December 2026

Copy-paste reference for running `predictive-state-learning` (`us-central1`)
manually without depending on a coding agent. Zero cloud mutations happen when
running `plan.py`, `batch_g4.py`, or `check_readiness.py`.

Set shared shell variables first:

```sh
export PROJECT=predictive-state-learning
export REGION=us-central1
export BUCKET=gs://predictive-state-learning-p1-artifacts
export WORKFLOW=psl-batch-supervisor
export WF_SA=psl-workflows@predictive-state-learning.iam.gserviceaccount.com
export WORKER_SA=psl-worker@predictive-state-learning.iam.gserviceaccount.com
cd /path/to/predictive-state-learning/research/platforms/gcp
```

---

## 1. Daily Readiness & Zero-Resource Check

```sh
# Full automated read-only check (GCP inventories + subnet + SA + APIs + TaCo pins + Drive)
python3 check_readiness.py --strict

# Verify live TaCo image digest, inputs.tar & bundle04.tar.gz generations (no download)
python3 plan.py artifact taco --check-remote

# Manual cloud inventory checks (all should return [])
gcloud compute instances list --project="$PROJECT" --limit=20 --quiet
gcloud compute disks list --project="$PROJECT" --limit=20 --quiet
gcloud compute instance-groups managed list --project="$PROJECT" --limit=20 --quiet
gcloud compute instance-templates list --project="$PROJECT" --limit=20 --quiet
gcloud compute operations list --project="$PROJECT" --filter="status!=DONE" --limit=20 --quiet
gcloud batch jobs list --location="$REGION" --project="$PROJECT" --limit=20 --quiet
gcloud workflows list --location="$REGION" --project="$PROJECT" --limit=20 --quiet
```

---

## 2. Cost Estimation (Zero Credit Offset)

Always estimate gross list cost (`1.35x` overhead, `0.0` credit offset) and
check live SKUs before launching any VM or Batch job:

```sh
python3 plan.py cost taco-g4 15
python3 plan.py cost taco-g4 20
python3 plan.py cost smolwam-l4 15 --egress-gib 1.0
python3 plan.py cost e2-standard-2 15
```

Check regional accelerator offerings & quota usage:

```sh
gcloud compute accelerator-types list --filter="name=nvidia-rtx-pro-6000" --project="$PROJECT" --limit=20 --format="table(name,zone,maximumCardsPerInstance)" --quiet
gcloud compute project-info describe --project="$PROJECT" --format="json(quotas)" --quiet
```

---

## 3. Supervised Batch Run via Cloud Workflows (`psl-workflows`)

Use this for bounded Batch runs (enforces `maxRetryCount == 0`, private VPC,
allowed machine types, queue/execution timeouts, and `config_sha256` checks):

```sh
# A. Deploy supervisor workflow (no persistent workflow stays running between sessions)
gcloud workflows deploy "$WORKFLOW" \
  --location="$REGION" \
  --source=workflows_batch_supervisor.yaml \
  --service-account="$WF_SA" \
  --call-log-level=log-errors-only \
  --project="$PROJECT" \
  --quiet

# B. Render a bounded non-stepping TaCo G4 preflight spec & build --flags-file JSON
export RUN=psl-batch-g4-qual-01
python3 batch_g4.py "$RUN" --profile taco-g4 --duration-seconds 900 > /tmp/job.json
python3 - <<'PY'
import json, os
spec = json.load(open("/tmp/job.json"))
run = os.environ["RUN"]
cfg_sha = spec["labels"]["psl-config-sha256-0"] + spec["labels"]["psl-config-sha256-1"]
payload = {
    "project": os.environ["PROJECT"],
    "location": os.environ["REGION"],
    "job_id": run,
    "config_sha256": cfg_sha,
    "job_body": spec,
    "max_queue_seconds": 300,
    "max_wait_seconds": 1200,
    "teardown_reserve_seconds": 240,
    "poll_interval_seconds": 15,
    "receipt_bucket": "predictive-state-learning-p1-artifacts",
    "receipt_object": f"runs/{run}/receipt.json",
    "delete_on_terminal": False,
}
open("/tmp/wf.flags.yaml", "w").write(json.dumps({"--data": json.dumps(payload, separators=(",", ":"))}) + "\n")
PY

# C. Submit asynchronously (safe to close terminal; Workflows keeps running)
gcloud workflows execute "$WORKFLOW" \
  --location="$REGION" \
  --flags-file=/tmp/wf.flags.yaml \
  --project="$PROJECT" \
  --format=json \
  --quiet
```

Monitor & inspect:

```sh
# Replace EXEC_ID with the UUID printed by `workflows execute`
gcloud workflows executions describe "$EXEC_ID" --workflow="$WORKFLOW" --location="$REGION" --project="$PROJECT" --format=json --quiet
gcloud batch jobs describe "$RUN" --location="$REGION" --project="$PROJECT" --format=json --quiet
gcloud batch tasks list --job="$RUN" --location="$REGION" --project="$PROJECT" --limit=20 --format=json --quiet
gcloud logging read "labels.batch_job_id=\"$RUN\"" --project="$PROJECT" --limit=100 --format=json --quiet
```

Clean up after saving outputs locally:

```sh
gcloud batch jobs delete "$RUN" --location="$REGION" --project="$PROJECT" --quiet
gcloud workflows delete "$WORKFLOW" --location="$REGION" --project="$PROJECT" --quiet
python3 check_readiness.py --strict
```

---

## 4. Headless Compute Engine GPU Fallback (`plan.py dev` / `template`)

Batch G4 runtime compatibility is unverified due to `us-central1` Spot capacity
stockout (`ZONE_RESOURCE_POOL_EXHAUSTED`), not software failure. Compute Engine
COS (`cos-125-19216-903-17`) is the qualified GPU fallback:

```sh
# Render VM creation command (45 min auto-DELETE, no external IP, auto-delete disk)
python3 plan.py dev taco-g4 us-central1-b psl-dev-taco 45

# Render reusable host template command (for --template in batch_g4.py)
python3 plan.py template taco-g4 psl-tmpl-taco-g4-v1

# Inspect live VM scheduling, disk auto-delete and absence of external IP
gcloud compute instances describe psl-dev-taco --zone=us-central1-b --project="$PROJECT" --format="json(scheduling,disks,networkInterfaces)" --quiet

# Delete VM early if done before deadline
gcloud compute instances delete psl-dev-taco --zone=us-central1-b --project="$PROJECT" --quiet
```

*(Note: interactive SSH via IAP OS Login remains deferred for consumer Gmail
`104500187873672029196`; use non-interactive startup scripts and exact-object GCS
recovery.)*

---

## 5. Recover & Verify GCS Artifacts (Exact Generation)

```sh
# List objects under a run prefix
gcloud storage ls "$BUCKET/runs/$RUN/" --project="$PROJECT" --quiet

# Inspect exact generation and hashes without downloading
gcloud storage objects describe "$BUCKET/runs/$RUN/receipt.json" --project="$PROJECT" --format=json --quiet

# Download by exact generation (#GEN) and verify local SHA-256
gcloud storage cp "$BUCKET/runs/$RUN/receipt.json#<GEN>" /tmp/receipt.json --project="$PROJECT" --quiet
shasum -a 256 /tmp/receipt.json

# Synthetic probe cleanup ONLY (never delete scientific/retained artifacts unless approved)
gcloud storage rm "$BUCKET/runs/$RUN/started.json" --if-generation-match="<GEN>" --project="$PROJECT" --quiet
```

---

## 6. Google Drive Archival & Restore (`psl-gdrive:`)

Operator workstation only (never expose `~/.config/rclone/rclone.conf` to
workers or Git):

```sh
# Freeze deterministic SHA-256 manifest + file list outside Git
python3 archive.py freeze my-bundle /path/to/src /tmp/psl-archive-manifests

# Dry-run, then one-way immutable upload to psl-gdrive:predictive-state-learning/<subpath>
python3 archive.py upload /path/to/src my-bundle --dry-run
python3 archive.py upload /path/to/src my-bundle

# Independent SHA-256 verification + Drive file-ID inventory audit
python3 archive.py checksum /tmp/psl-archive-manifests/my-bundle.sha256 my-bundle
python3 archive.py audit /tmp/psl-archive-manifests/my-bundle.manifest.json my-bundle /tmp/psl-archive-manifests/my-bundle.drive_inventory.json

# Independent restore SHA-256 check (spec_json = [{"remote_subpath": "...", "expected_sha256": "..."}])
python3 archive.py restore-check /tmp/psl-archive-manifests/restore_spec.json

# Check quota & top-level folder isolation
rclone about psl-gdrive: --json
rclone lsd psl-gdrive:

# Restore one specific archived file manually
rclone copyto "psl-gdrive:predictive-state-learning/evidence/qualification-2026-12-17/iam/after_bucket_iam.json" /tmp/after_bucket_iam.json

# Refresh OAuth token if Testing refresh token expires (~7 days)
rclone config reconnect psl-gdrive:
```

---

## 7. Local Git, Tests & Draft PR Checks

```sh
cd /path/to/predictive-state-learning

# Check branch synchronization & PR stack status
git fetch origin
git status --short
gh pr view 16 --json number,state,isDraft,baseRefName,headRefName,headRefOid,mergeable
gh pr view 17 --json number,state,isDraft,baseRefName,headRefName,headRefOid,mergeable
gh pr view 18 --json number,state,isDraft,baseRefName,headRefName,headRefOid,mergeable

# Focused GCP workflow tests (<1 s)
.venv/bin/python -m pytest -q research/platforms/gcp/test_workflow.py

# Full infrastructure + storage + recovery regression suite (~4 min)
.venv/bin/python -m pytest -q tests research/platforms/gcp/test_workflow.py research/platforms/smolwam/test_object_storage.py research/platforms/smolwam/test_recovery_gate.py

# Hygiene check before committing (must output nothing)
grep -rn "gmail\.com" research/ AGENTS.md || true
```

---

## 8. Emergency Stop & Clean Teardown

If a workflow stalls, disconnects, or exceeds expectations:

```sh
# 1. Stop Workflow supervision (does NOT automatically cancel an already-running Batch job)
gcloud workflows executions cancel "$EXEC_ID" --workflow="$WORKFLOW" --location="$REGION" --project="$PROJECT" --quiet

# 2. Explicitly cancel Batch job and reserve >=240 s for VM termination
gcloud batch jobs cancel "$RUN" --location="$REGION" --project="$PROJECT" --quiet
gcloud batch jobs describe "$RUN" --location="$REGION" --project="$PROJECT" --format="value(status.state)" --quiet

# 3. Export job JSON locally before deleting Batch record, then remove workflow/stray VMs
gcloud batch jobs describe "$RUN" --location="$REGION" --project="$PROJECT" --format=json --quiet > /tmp/stopped-job.json
gcloud batch jobs delete "$RUN" --location="$REGION" --project="$PROJECT" --quiet
gcloud workflows delete "$WORKFLOW" --location="$REGION" --project="$PROJECT" --quiet

# 4. Confirm zero live instances, disks, MIGs, templates, Batch jobs or ops
python3 check_readiness.py --strict
```
