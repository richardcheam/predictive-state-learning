# Batch CPU qualification record · 16 December 2026

**CPU qualification passed and closed.** No repeat of either CPU fixture.
G4 Batch qualification and Cloud Workflows supervision remain unapproved and
held behind separate owner authorization.

## Verified IAM and service-agent state

- `2026-12-16T15:32:03.350Z`: the active project owner identity added project-scoped
  `roles/batch.agentReporter` on
  `psl-worker@predictive-state-learning.iam.gserviceaccount.com` (`SetIamPolicy`).
  No other Batch role was granted to the worker; `roles/logging.logWriter` and
  exact-object conditional bucket roles remain unchanged.
- `2026-12-16T15:32:23.370Z`: `service-agent-manager@system.gserviceaccount.com`
  provisioned `service-978415941548@gcp-sa-cloudbatch.iam.gserviceaccount.com`
  with `roles/batch.serviceAgent`.
- Observed ~20–60 s IAM propagation lag on the first VM (`15:33:02Z`–`15:33:16Z`
  transient `PermissionDenied` on `batch.states.report`, resolved by
  `15:33:28.348Z`).

## CPU attempt dispositions

All three runs used `us-central1` (`us-central1-f`), `e2-standard-2` (`STANDARD`),
`batch-cos-stable-official-20261208-01-p00`, 30 GB auto-delete `pd-balanced`
boot disk, private subnet `psl-p1-iowa` (`noExternalIpAddress: true`), worker
`psl-worker@predictive-state-learning.iam.gserviceaccount.com`, and pinned image
`gcr.io/google.com/cloudsdktool/google-cloud-cli@sha256:558671688c91ef65a29b78feccc09f33096aa976ff7b47d61c863e355469a583`.

| Attempt | Job UID / VM (`us-central1-f`) | Window (UTC, VM insert→delete) | Disposition | Verified evidence |
|---|---|---|---|---|
| `psl-batch-probe-1216a` | `psl-batch-probe-12-d3969cd9-114f-4d560` / `...-lcbh` (`7617733241101816310`) | `15:32:41.683Z` → `15:34:36.711Z` (115.03 s) | **Failed (exit 1)** | Missing `SSL_CERT_FILE`: `urllib.error.URLError: [SSL: CERTIFICATE_VERIFY_FAILED]` at `15:33:54.237Z` reading `inputs/psl-batch-probe-1216a/fixture.txt#1797435140413834` (29 B). No `runs/` output written. |
| `psl-batch-probe-1216c` | `psl-batch-probe-12-c0c393ab-4af7-4d1b0` / `...-lz1q` (`4641481811628593411`) | `15:36:12.871Z` → `15:37:47.219Z` (94.35 s) | **Succeeded (exit 0)** | Added `SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt`. Read `fixture.txt#1797435348789516` (`dd0f9c7a...29925`); wrote `result.json#1797435429497889` (118 B, SHA-256 `5bc7497c...fb42b`) and `receipt.json#1797435429620225` (112 B, SHA-256 `053f2ff9...6f4f`). |
| `psl-batch-probe-1216b` | `psl-batch-probe-12-3815f756-7faa-491e0` / `...-gcmh` (`738226781543140978`) | `15:39:10.185Z` → `15:42:52.800Z` (222.62 s) | **Cancelled** | `CREATED` `15:38:44.191Z`, `SCHEDULED` `15:38:48.110Z`, `RUNNING` `15:40:02.928Z`. Uploaded create-only `started.json#1797435605660126` (51 B, SHA-256 `c42e1078...fdf9`, `15:40:05Z`) **~41 s before** `CANCELLATION_IN_PROGRESS` (`15:40:46.006Z`). Task `0` `FAILED` exit `125` at `15:41:01.151Z`; job `CANCELLED` `15:43:31.421Z` (`runDuration: 208.494s`). |

## Independent artifact verification and cancellation latency

- `python3 batch_fixture.py verify psl-batch-probe-1216c` returned
  `{"receipt_generation": "1797435429620225", "generation": "1797435429497889", "sha256": "5bc7497c20de608f52bbabd0d8c996c74548718a693b79caf11ba2a91b4fb42b", "verified": true}`.
- Recomputing `output(b"psl batch synthetic input v1\n")` matched `result.json`
  byte-for-byte (`sha256` of input `dd0f9c7aafc14faa8486b11f9505c714ece19049f9f18fa0d3b61a8bde129925`,
  29 bytes; `result.json` SHA-256 `5bc7497c20de608f52bbabd0d8c996c74548718a693b79caf11ba2a91b4fb42b`).
- **Operational supervision latency constraint (measured on `1216b`):**
  admission-to-terminal took **287.23 s** (~287 s), and
  `CANCELLATION_IN_PROGRESS` to terminal `CANCELLED` took **165.42 s** (~165 s;
  Compute VM deletion completed at +126.8 s, MIG at +143.7 s, template at
  +156.1 s). Future Workflows or operator timers must budget at least ~3 minutes
  beyond task/cancel invocation for Batch teardown and still verify VM/disk
  inventories independently.

## Cleanup and cost reconciliation

- **Resource cleanup:** Batch deleted each job's MIG, VM, boot disk, and
  instance template upon termination (`1216a` and `1216c` job records were
  deleted before recovery). After exporting complete `1216b` job and task JSON
  and Cloud Logging records locally outside the repo, `psl-batch-probe-1216b`
  was deleted. Independent checks confirmed `gcloud batch jobs list`, `compute
  instances list`, `compute disks list`, `compute instance-groups managed list`,
  `compute instance-templates list`, and pending `compute operations list` are
  all empty (`[]`).
- **Synthetic probe objects (339 B total, deleted):** After local archival and
  SHA-256 verification, all five synthetic probe objects were deleted by exact
  `--if-generation-match` on 16 December 2026:
  `inputs/psl-batch-probe-1216a/fixture.txt#1797435140413834`,
  `inputs/psl-batch-probe-1216c/fixture.txt#1797435348789516`,
  `runs/psl-batch-probe-1216b/started.json#1797435605660126`,
  `runs/psl-batch-probe-1216c/result.json#1797435429497889`, and
  `runs/psl-batch-probe-1216c/receipt.json#1797435429620225` in
  `gs://predictive-state-learning-p1-artifacts/`. Live `inputs/psl-batch-probe-*`
  and `runs/psl-batch-probe-*` listings matched zero objects (any soft-deleted
  versions remain governed by the bucket's soft-delete retention policy).
- **Estimated vs. billed costs (against US$0.10 gross allowance):**
  - *Estimated compute* (`e2-standard-2` Iowa on-demand US$0.06701142/h across
    432.00 s = 0.1200 h VM insert-start-to-delete-end): `1216a` US$0.00214 +
    `1216c` US$0.00176 + `1216b` US$0.00414 = **US$0.00804**.
  - *Estimated disk + tiny ops + 1.35x gross overhead*: 30 GB `pd-balanced`
    (~US$0.00050) + GCS/Logging (<US$0.001) + 1.35x factor ->
    **~US$0.012–US$0.015 estimated gross** (conservatively `<US$0.020` gross).
  - *Billed cost*: **unverified** (Cloud Billing export/reports not queried).
  - *Disposition*: US$0.10 qualification closed with ~US$0.08–US$0.088
    estimated headroom unspent; no new workload authorized.
