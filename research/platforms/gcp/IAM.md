# Least-privilege GCP IAM architecture · 17 December 2026

Orchestration and workload execution identities are strictly separated in
`predictive-state-learning` (`978415941548`). No service account keys exist
for any project service account; Cloud Workflows authenticates using its
attached Google-managed OAuth identity.

## Identity separation

| Identity | Purpose | Project / SA / Bucket permissions |
|---|---|---|
| `psl-workflows@predictive-state-learning.iam.gserviceaccount.com` | Cloud Workflows Batch supervisor (orchestration only) | Project: `roles/batch.jobsEditor`, `roles/logging.logWriter`. Service account: `roles/iam.serviceAccountUser` **scoped exclusively** to `psl-worker`. Bucket `gs://predictive-state-learning-p1-artifacts`: conditional `roles/storage.objectViewer` limited strictly to `runs/.../receipt.json`. Zero Compute SSH/admin roles, zero build/registry write roles, zero access to inputs/sealed artifacts or `result.json`, zero user-managed keys (`[]`). |
| `psl-worker@predictive-state-learning.iam.gserviceaccount.com` | Batch / GCE execution worker identity | Project: `roles/batch.agentReporter`, `roles/logging.logWriter`. Bucket: conditional `roles/storage.objectViewer` (`inputs/*`, `runs/*`) and `roles/storage.objectCreator` (`runs/*`). |
| `psl-build@predictive-state-learning.iam.gserviceaccount.com` | Image builder identity | Project: `roles/logging.logWriter`. Bucket: conditional `roles/storage.objectViewer` (`build/*`). |
| `978415941548-compute@developer.gserviceaccount.com` | Compute Engine default SA (unused) | Zero project IAM bindings. |

## Conditional Cloud Storage binding on `psl-workflows`

Granted on `gs://predictive-state-learning-p1-artifacts` with condition title
`psl-workflows-receipt-read-only`:

```cel
resource.type == "storage.googleapis.com/Object" &&
resource.name.startsWith("projects/_/buckets/predictive-state-learning-p1-artifacts/objects/runs/") &&
resource.name.endsWith("/receipt.json")
```

Live negative verification (`0f753b56-290e-4a29-bf88-c7982ab9f6c7`) confirmed
that `psl-workflows` reads `runs/.../receipt.json` metadata (`HTTP 200`,
generation `1797470970935721`) while reading `runs/.../result.json` fails
closed with `HTTP 403`.

## Delta verified 17 December 2026

Before-and-after project, `psl-worker`, `psl-workflows`, `psl-build`, and bucket
IAM snapshots plus `keys list --managed-by=user` (`[]`) are archived locally
under `/tmp/psl-iam-evidence/` and backed up on Google Drive under
`psl-gdrive:predictive-state-learning/evidence/qualification-2026-12-17/iam/`.

- **Created:** `psl-workflows@predictive-state-learning.iam.gserviceaccount.com` (`uniqueId: 117363543473169092582`).
- **Project policy (`etag: BwZiySw9Mqs=` → `BwZiyj05Slc=`):** Added only `roles/batch.jobsEditor` and `roles/logging.logWriter` for `psl-workflows`.
- **SA policy (`psl-worker`, `etag: ACAB` → `BwZiyjx--UY=`):** Added only `roles/iam.serviceAccountUser` for `psl-workflows`.
- **Bucket policy (`etag: CAQ=` → `CAU=`):** Added only conditional `psl-workflows-receipt-read-only` (`roles/storage.objectViewer`).
- **Deployer `actAs`:** Operator holds project `roles/owner`, which already includes `iam.serviceAccounts.actAs` for deploying workflows as `psl-workflows`; no extra deployer grants were made.
