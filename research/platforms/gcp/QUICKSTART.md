# GCP quick start

**Infrastructure freeze (17 December 2026):** The dedicated MLOps development
phase is closed. Preserve all qualified infrastructure, `psl-workflows` IAM,
pinned runtime images, staged inputs, and Google Drive / LaCie archives.
Headless Compute Engine (`cos-125-19216-903-17`, `plan.py dev`) remains the
qualified GPU fallback; Batch G4 runtime compatibility is unverified due to live
Spot capacity stockout (not software failure) and must not be repeated solely
to check an infrastructure box. Interactive OS Login and additional
infrastructure integrations remain deferred; retention extensions remain
pending Richard's explicit approval. Future infrastructure work must address a
concrete scientific programme requirement, performing non-stepping qualification
immediately before authorized GPU execution while reusing existing artifacts.

Operational guide for `research/platforms/gcp` (agent-independent across Codex,
Gemini, Claude and local shells). Use [CHEATSHEET.md](CHEATSHEET.md) for
copy-paste operator commands, and read [execution modes](../gcp_execution_modes.md),
[workflow](gcp_workflow.md), [IAM](IAM.md), [CPU qualification](BATCH_QUALIFICATION.md),
[GPU record](BATCH_GPU_QUALIFICATION.md), [Workflows record](WORKFLOWS_QUALIFICATION.md)
and [archival policy](ARCHIVAL_POLICY.md).

## 1. Readiness and switching coding agents

Run one read-only check before any infrastructure action or session handoff:

```sh
cd research/platforms/gcp
python3 check_readiness.py --strict
```

Any agent resumes from [NEXT.md](../../NEXT.md), [HANDOFF.md](../../HANDOFF.md)
and `check_readiness.py --strict` without session-specific state:
- **Authenticated CLI & readiness:** `gcloud` (`predictive-state-learning`), deterministic Python tools (`plan.py`, `batch_fixture.py`, `batch_g4.py`, `archive.py`, `ledger.py`, `check_readiness.py`), and `rclone v1.76.1` (`psl-gdrive:`). `check_readiness.py --strict` verifies zero residual instances, disks, MIGs, instance templates, Batch jobs, pending Compute operations, and deployed Workflows (`us-central1`), plus subnet PGA, `psl-worker`, API states, live TaCo artifact/bundle generations, and Drive isolation.
- **Official skills & MCP:** `google-cloud-developer` plugin (`gcloud`, `finding-google-skills`, `retrieving-developer-knowledge`, `google-cloud-recipe-auth`, `google-cloud-recipe-onboarding`). `developerknowledge.googleapis.com` stays disabled (`Forbidden`/HTTP 403); official Compute Engine and Cloud Logging MCP templates remain disabled in [mcp.readonly.example.toml](mcp.readonly.example.toml). `workflows.googleapis.com` and least-privilege `psl-workflows` orchestration IAM ([IAM.md](IAM.md)) are enabled/configured, with no persistent workflows left deployed (`psl-batch-supervisor-qual` deleted after qualification).

## 2. Starting development mode (Compute Engine)

Use `plan.py` to render (never auto-execute) a private COS VM or reusable host template:

```sh
python3 plan.py dev taco-g4 us-central1-b psl-dev-taco 45
python3 plan.py dev smolwam-l4 us-central1-b psl-dev-smoke 45
python3 plan.py template taco-g4 psl-tmpl-taco-g4-v1
```

Before connecting, verify provider `DELETE` deadline, `--no-restart-on-failure`,
auto-delete disk and absence of external IP:

```sh
gcloud compute instances describe psl-dev-taco --zone=us-central1-b --project=predictive-state-learning --format='json(scheduling,disks,networkInterfaces)'
gcloud compute ssh psl-dev-taco --zone=us-central1-b --project=predictive-state-learning --tunnel-through-iap
```

Mount editable source under `/var/lib/psl-dev/code` (outside read-only COS root),
stage pinned inputs via `../smolwam/object_storage.py` (`SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt`),
and run the pinned container with `--network=none` so processes can be restarted
inside `psl-debug` (`sudo docker start -ai psl-debug`) within the VM lifetime.

### OS Login status (re-verified 16 December 2026)

Read-only inspection confirmed `enable-oslogin: true` in project metadata, while
`gcloud compute os-login describe-profile --project=predictive-state-learning`
returned `{"name": "104500187873672029196"}` with zero POSIX accounts and zero
SSH keys. The active consumer Gmail identity remains external to standalone
organization `871385632658` under `iam.allowedPolicyMemberDomains`
([access diagnosis](../smolwam/gcp_execution_access_2026-12-13.md)). Keep
headless Compute Engine execution (non-interactive startup script + exact-object
GCS recovery) as the qualified fallback; owner action to enable interactive IAP
is supplying an org-eligible Cloud Identity/Workspace user.

## 3. Reusing runtime artifacts

Never rebuild images or re-download datasets when a valid pinned artifact exists:

```sh
python3 plan.py artifact taco --check-remote
```

Checks expiry (`2026-12-30T11:51:00Z`), `@sha256:` image digest, `#<generation>`
pins and remote byte sizes for both `inputs.tar#1797421845041317` and
`bundle04.tar.gz#1797429822679277` without downloading bytes.

## 4. Estimating costs

Price every candidate allocation at zero credit offset before requesting approval:

```sh
python3 plan.py cost taco-g4 15
python3 plan.py cost smolwam-l4 15 --egress-gib 1.0
```

Reprice against live console/billing SKUs immediately before execution approval.

## 5. Preparing an authorized experiment (Batch)

- **CPU path (qualified & closed — do not repeat):** `batch_fixture.py` proved
  private subnet execution (`psl-batch-probe-1216c`), `roles/batch.agentReporter`,
  `SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt`, exact-generation verification,
  and active-task cancellation (`1216b`: ~165.4 s cancellation-to-terminal, ~287.2 s
  admission-to-terminal). See [BATCH_QUALIFICATION.md](BATCH_QUALIFICATION.md).
- **GPU preflight path (prepared & locally tested; requires separate approval):**

```sh
python3 batch_g4.py psl-batch-g4-qual-01 --profile taco-g4 --template psl-tmpl-taco-g4-v1 > /tmp/g4-qual.json
python3 batch_g4.py psl-batch-l4-qual-01 --profile smolwam-l4 > /tmp/l4-qual.json
```

Keep `maxRetryCount: 0`, `TACO_NONSTEPPING=1`, `noExternalIpAddress: true`, and
use `ledger.py` to record each attempt in append-only JSONL (credentials rejected).

## 6. Submitting, monitoring, recovering, cancelling and cleaning up

Only submit after explicit owner authorization and budget lock:

```sh
gcloud batch jobs submit "$RUN" --location=us-central1 --project=predictive-state-learning --config=/tmp/job.json
gcloud batch jobs describe "$RUN" --location=us-central1 --project=predictive-state-learning --format='json(status)'
gcloud logging read "labels.batch_job_id=\"$RUN\"" --project=predictive-state-learning --limit=50
```

1. **Recover outputs:** Verify exact-generation GCS receipt and SHA-256 (`batch_fixture.py verify "$RUN"` or platform `recovery_gate.py`).
2. **Cancel on wall-clock limit:** `gcloud batch jobs cancel "$RUN" --location=us-central1 --project=predictive-state-learning`, wait for terminal state (reserve ≥240 s based on measured 165.4 s teardown), export job/task JSON locally outside Git, then `gcloud batch jobs delete`.
3. **Verify zero residual compute:** Run `python3 check_readiness.py --strict` to confirm `0` instances, disks, MIGs, templates, Batch jobs, pending Compute operations and deployed Workflows.
4. **Cloud Workflows supervision (`psl-workflows`):** [workflows_batch_supervisor.yaml](workflows_batch_supervisor.yaml) is live-qualified across policy guardrails, non-blocking `http.post` submission, async disconnect recovery, `config_sha256` duplicate reconciliation (`psl-config-sha256-{0,1}`), narrow conditional `receipt.json` IAM (`HTTP 403` on `result.json`), queue/execution deadline cancellation, and interruption takeover ([WORKFLOWS_QUALIFICATION.md](WORKFLOWS_QUALIFICATION.md)). Deploy with `--service-account=psl-workflows@predictive-state-learning.iam.gserviceaccount.com --call-log-level=log-errors-only` when supervising approved runs, then delete after closeout. Live `taco-g4` Spot Batch preflight hit `ZONE_RESOURCE_POOL_EXHAUSTED` in `us-central1-c` and cancelled cleanly at `300 s` queue cutoff (`$0.00` VM spend; [BATCH_GPU_QUALIFICATION.md](BATCH_GPU_QUALIFICATION.md)).

## 7. Archiving completed evidence and recovering interrupted transfers

Operator-side only (never expose `rclone.conf` or Drive tokens to GCP workers or Git):

```sh
python3 archive.py freeze my-bundle /path/to/src /tmp/psl-archive-manifests
python3 archive.py upload /path/to/src my-bundle --dry-run
python3 archive.py upload /path/to/src my-bundle
python3 archive.py checksum /tmp/psl-archive-manifests/my-bundle.sha256 my-bundle
python3 archive.py audit /tmp/psl-archive-manifests/my-bundle.manifest.json my-bundle /tmp/psl-archive-manifests/my-bundle.drive_inventory.json
python3 archive.py restore-check /tmp/psl-archive-manifests/restore_spec.json
```

If an upload is interrupted, re-run `archive.py upload` (`copy --immutable --drive-skip-gdocs`, never `sync`/`move`/`dedupe`/`delete`), then run `checksum` + `audit` + `restore-check`. If a Testing OAuth refresh token expires (~7 days), run `rclone config reconnect psl-gdrive:` locally using the same Client ID. Keep LaCie and GCS sources untouched until independent restore verification is signed off.
