# Research archival policy · 16 December 2026

Google Drive (Google AI Pro / 5 TB Google One) is the primary long-term
research archive for `predictive-state-learning`, replacing LaCie as the
mandatory archival destination. Active workload storage and container registries
remain on Google Cloud.

## Storage-tier boundaries

| Tier | Role | Retention and disposition |
|---|---|---|
| **Google Cloud Storage** (`gs://predictive-state-learning-p1-artifacts`) | Active workload inputs, outputs, receipts and independent recovery | Disposable after verified archival and owner-approved expiry (TaCo retention deadline 30 December 2026 11:51 UTC). |
| **Artifact Registry** (`us-central1-docker.pkg.dev/predictive-state-learning/...`) | Reusable pinned runnable images by immutable digest | Retained only through active development/campaigns under explicit expiry dates (ContactWorld exception decision 18 December 2026 06:00 UTC). |
| **Google Drive** (Google AI Pro, 5 TB Google One) | Primary long-term archive for completed research artifacts, permitted datasets, checkpoints, runtime archives, videos and evidence | Private owner-controlled archive (`psl-gdrive:predictive-state-learning/`). Restricted access; no sharing links. |
| **LaCie** (`/Volumes/LaCie/Research/predictive-state-learning`) | Historical local external archive | **Keep untouched** until migration to Google Drive, explicit SHA-256 inventory audit, and full independent restore verification of irreplaceable artifacts complete and Richard explicitly approves source deletion. |

## Mechanism evaluation

| Mechanism | Strengths | Limitations and risks | Verdict |
|---|---|---|---|
| **Google Drive for desktop** (`/Applications/Google Drive.app`; linked to a separate account, not the 5 TB research account) | Zero GCP API activation; convenient read-only human browsing/previewing in Stream mode. | Finder provides no native SHA-256 verification; bidirectional sync risks accidental deletions, conflicts or `.DS_Store` pollution; macOS File Provider caches large hydrated files on internal SSD. | **Not suitable** for automated archival; optional read-only viewer only. |
| **`rclone` (`rclone v1.76.1` + dedicated operator OAuth Desktop client ID)** | Resumable chunked Drive API v3 uploads (`--drive-chunk-size 64M`), `--drive-skip-gdocs` (no Docs conversion), one-way `copy --immutable` collision guard, explicit `rclone checksum sha256`, `rclone lsjson -R --hash --hash-type sha256` file-ID inventory, and least-privilege `drive.file` scope. | Must never use `sync`, `move`, `dedupe`, or `delete`; external OAuth apps in **Testing** can expire refresh tokens after ~7 days (requires local operator reauthorization; if the OAuth client is lost, a new `drive.file` client cannot see prior client-created files unless re-granted). | **Recommended** automated mechanism (implemented in `archive.py`). |
| **Official Google Drive API v3 directly** (custom Python script) | Direct `uploadType=resumable` (256 KiB chunk multiple, `sha256Checksum` output-only metadata on binary files). | Duplicates mature `rclone` transfer/retry/hash CLI logic. | **Fallback only** (for missing remote hash edge cases or lightweight metadata queries). |

## Reconciliation with PR #18 independent review (`PRR_kwDOWNTcZc8AAAABfEDp4w`)

1. **`drive.file` isolation, root ownership & 7-day token lifecycle:** The archive root `predictive-state-learning/` was created directly by the dedicated `predictive-state-learning` Desktop OAuth client (`978415941548-8uc5jqogpl1n7iftt3gm2uekrj7r70cu.apps.googleusercontent.com`) under `scope = drive.file` on the owner's 5 TB Google One account. `rclone lsd psl-gdrive:` lists **only** `predictive-state-learning` (proving out-of-scope isolation from the rest of personal Drive). Because external Testing OAuth refresh tokens can expire after 7 days, unattended cron reliance is avoided and local operator reauthorization (`rclone config reconnect psl-gdrive:`) is documented; never broaden scope to `drive` to bypass Testing limits, and preserve the stable OAuth Client ID so `drive.file` ownership stays intact. Keep `rclone.conf` strictly off `psl-worker`, `psl-build`, Batch jobs, and Git.
2. **Explicit SHA-256 verification beyond `--checksum` fallback:** `rclone copy --immutable --checksum` is treated solely as a transfer guard (not proof of SHA-256 or provider-side WORM retention). Every migrated bundle is verified with explicit `rclone checksum sha256 <bundle>.sha256 <remote>` (`archive.py checksum`) **and** `rclone lsjson -R --hash --hash-type sha256 --files-only` (`archive.py audit`), enforcing 1-to-1 path parity, zero duplicate paths or Drive file IDs, exact byte counts, and non-empty remote `sha256` hashes saved alongside Drive file IDs (`*.drive_inventory.json`). If any remote `sha256` is absent, `archive.py audit` fails closed so affected files are streamed back and hashed locally. Restore and verify every irreplaceable artifact before ever deleting its last verified source.
3. **Interruption recovery, collision safety & binary preservation:** Resumable uploads do not assume restarting an interrupted `rclone` process resumes from an exact byte offset; `archive.py` uses one-way `copy --immutable --drive-skip-gdocs` only (never `sync`, `move`, `dedupe`, or `delete`, and never Google Docs conversion). Synthetic interruption/collision qualification (`_qual_interrupt`, 3 files, 1,572,910 B) verified: partial upload → full idempotent rerun → `--immutable` blocking overwrite of modified `nested/c.txt` (`immutable file modified`) → `rclone checksum sha256` (`0 differences found`) → `archive.py audit` (zero duplicates, exact Drive file IDs) → `archive.py restore-check` on all 3 files.
4. **Consumer quotas & transfer pricing separation:** Google's published 750 GB/day upload quota applies explicitly to Workspace accounts; consumer Google One accounts remain subject to standard Drive API quotas (`tpslimit 8` applied) and unpublished consumer abuse throttles. Uploading existing local/LaCie bytes (~46.5 GiB across 13,281 files) incurs **US$0.00 GCP egress**. Any future export from GCS or Artifact Registry must be quoted separately in GiB (source region e.g. `us-central1` → destination internet at ~US$0.12/GiB, plus retries and tax) before approval.
5. **Per-bundle licensing, privacy, OCI images & source retention:** Each bundle requires per-bundle license/privacy verification before upload and remains **Private / Restricted** (no link sharing). Sealed boundaries (AnyGoal evaluation split, P2-A reviewer package, E01 held-out manifest) remain intact. Public regenerable datasets (e.g., JW01, hashes in `research/experiments/JW01/artifact_sha256.txt`) are skipped. Any future OCI image archival must preserve raw manifest, config, all layers and original digest and pass runtime restore checks before Artifact Registry deletion. **Do not delete LaCie, local artifacts, or GCS generations on upload success alone.**

## Verified migration status (16 December 2026)

| Destination under `psl-gdrive:predictive-state-learning/` | Source | Files | Bytes | Explicit SHA-256 + Drive ID audit |
|---|---|---:|---:|---|
| `evidence/mlops-01-batch-cpu/` | `/tmp/psl-batch-recovery` | 8 | 594,118 | Verified (`0` diffs; `*.drive_inventory.json` saved) |
| `local/checkpoints_e0/` | `checkpoints_e0` | 15 | 28,004,331 | Verified (`0` diffs; `*.drive_inventory.json` saved) |
| `local/checkpoints_stage1/` | `checkpoints_stage1` | 19 | 44,306,409 | Verified (`0` diffs; `*.drive_inventory.json` saved) |
| `local/oc01_stage1_artifacts/` | `~/oc01_stage1_artifacts` | 131 | 1,247,077,389 | Verified (`0` diffs; `*.drive_inventory.json` saved) |
| `lacie/` | `/Volumes/LaCie/Research/predictive-state-learning` | 13,108 | 45,665,610,854 | Verified (`0` diffs; `lacie.drive_inventory.json` saved) |
| `manifests/` | `/tmp/psl-archive-manifests` | 21 | 8,141,985 | Verified (`0` diffs; `manifests.drive_inventory.json` saved) |

- **Total archived & verified:** **13,302 files**, **46,993,735,086 bytes** (**43.766 GiB**), `49.364 GiB` used of `5 TiB` (`4.952 TiB` free); **US$0.00 GCP egress**.
- **Independent restore verification (`archive.py restore-check`):** Restored and byte-matched all 5 authoritative verification files (`taco-vitasoy-01` firm video `defcd0c6...`, gentle video `bd852e89...`, `force-and-motion.png` `98766f9d...`, MLOps-01 `1216c-result.json` `5bc7497c...`, and OC01 `examples_Aonly_s0.npz` `d168c1ac...`).
- **Source retention:** All source files on `/Volumes/LaCie/Research/predictive-state-learning`, `~/oc01_stage1_artifacts`, `checkpoints_*`, GCS, and Artifact Registry remain **untouched** pending separate owner authorization. LaCie is safe to eject/unplug.
