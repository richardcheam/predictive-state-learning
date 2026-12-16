# Research archival policy · 16 December 2026

Google Drive (Google AI Pro / 5 TB Google One) is the primary long-term
research archive for `predictive-state-learning`, replacing LaCie as the
mandatory archival destination. Active workload storage and container registries
remain on Google Cloud.

## Storage-tier boundaries

| Tier | Role | Retention and disposition |
|---|---|---|
| **Google Cloud Storage** (`gs://predictive-state-learning-p1-artifacts`) | Active workload inputs, outputs, receipts and independent recovery | Disposable after verified archival and owner-approved expiry (for example, TaCo retention deadline 30 December 2026 11:51 UTC). |
| **Artifact Registry** (`us-central1-docker.pkg.dev/predictive-state-learning/...`) | Reusable pinned runnable images by immutable digest | Retained only through active development/campaigns under explicit expiry dates. |
| **Google Drive** (Google AI Pro, 5 TB Google One) | Primary long-term archive for completed research artifacts, permitted datasets, checkpoints, runtime archives, videos and evidence | Private owner-controlled archive (`predictive-state-learning/`). Primary long-term retention after manifest + hash verification. |
| **LaCie** (`/Volumes/LaCie/Research/predictive-state-learning`) | Historical local external archive | **Keep untouched** until migration to Google Drive and independent restore verification (re-download + SHA-256 check) pass and Richard explicitly approves any source deletion. |

## Mechanism evaluation

Evaluated three mechanisms against official capabilities and local host state:

| Mechanism | Strengths | Limitations and risks | Verdict |
|---|---|---|---|
| **Google Drive for desktop** (installed at `/Applications/Google Drive.app`; currently linked to a separate account, not the 5 TB research account) | Zero GCP API activation; convenient read-only human browsing/previewing in Stream mode. | Finder provides no native SHA-256/MD5 checksum verification; bidirectional sync risks accidental deletions, conflict copies or `.DS_Store` pollution; macOS File Provider caches large hydrated files on the internal SSD rather than external storage. | **Not suitable** for automated archival; optional read-only viewer only. |
| **`rclone` (Google Drive backend + dedicated operator OAuth Desktop client ID)** (installed locally: `rclone v1.76.1`; `drive.googleapis.com` enabled in `predictive-state-learning`) | Resumable chunked uploads via Drive API v3 (256 KiB-aligned chunks); native server-side SHA-256/MD5 verification (`rclone check --checksum`, `rclone hashsum sha256`); one-way `--immutable` / `copy` semantics; `--dry-run` and `--fast-list`; supports least-privilege `drive.file` OAuth scope restricting access strictly to files/folders created by the archive tool. | Requires owner-created Desktop app OAuth 2.0 Client ID in Cloud Console (to avoid shared public client throttling) and local `rclone` authorization against the designated 5 TB Google One account. | **Recommended** automated archival mechanism. |
| **Official Google Drive API v3 directly** (custom Python script) | Direct `uploadType=resumable` (256 KiB chunk multiple rule, 5 TB max file size, 750 GB / rolling 24 h account upload cap), `drive.file` scope, output-only `sha256Checksum` metadata on binary files. | Requires the same `drive.googleapis.com` API activation and OAuth client setup as `rclone` while duplicating mature resumable-upload, retry and reconciliation logic. | **Fallback only** (lightweight manifest/metadata queries if needed). |

## Recommended migration approach and operational requirements

1. **OAuth setup and target designation (prerequisites; `rclone v1.76.1` installed and `drive.googleapis.com` enabled):** Richard designates the target 5 TB Google Drive account, creates a **Private / Restricted** root folder (`predictive-state-learning/`), creates a dedicated **Desktop app** OAuth 2.0 Client ID in Cloud Console (OAuth consent screen with his 5 TB Google One account as test user and `https://www.googleapis.com/auth/drive.file` scope), configures `rclone` locally (`~/.config/rclone/rclone.conf`, outside Git and off workers), and approves the first manifest plus dry-run/pilot transfer.
2. **Pre-transfer manifest freeze:** Generate immutable per-bundle manifests (`ARCHIVE_MANIFEST.json` and `SHA256SUMS`) recording relative path, byte size, SHA-256, artifact ID, source GCS generation or Artifact Registry digest where applicable, and license/privacy disposition. Keep `.DS_Store` and temporary scratch excluded.
3. **One-way resumable transfer from local/LaCie:** Dry-run first (`rclone copy --dry-run`), then upload one-way from existing local/LaCie copies using `rclone copy --immutable --checksum` so existing archives are never overwritten or re-downloaded from GCS.
4. **Remote integrity and independent restore verification:** Verify server-side hashes across all uploaded files (`rclone check --checksum` / Drive API `sha256Checksum`), then perform an independent restore test by downloading a verification bundle back to a clean scratch path and checking `sha256sum` against the frozen manifest.
5. **Retain sources until sign-off:** Keep `/Volumes/LaCie/Research/predictive-state-learning` and `~/oc01_stage1_artifacts` intact until migration and restore verification are complete and Richard explicitly authorizes any source cleanup.

## Security and credential isolation

- **Never expose personal Google Drive credentials**, OAuth refresh tokens, client secrets or `rclone.conf` to GCP experiment workers (`psl-worker`), Cloud Build (`psl-build`), Batch jobs or Git.
- Run all archival transfers exclusively from the operator's local workstation (or a separately approved non-worker operator host).
- Keep the Drive archive root **Private / Restricted** (no link sharing). Preserve existing sealed boundaries (AnyGoal evaluation split, P2-A reviewer package, E01 held-out manifest).

## Footprint, transfer cost, licensing and privacy

- **Observed local archive footprint (16 December 2026):**
  - `/Volumes/LaCie/Research/predictive-state-learning/`: **~45.3 GB** (`runs/` 44 GB: `cw-peg-01` 18 GB, `taco-vitasoy-01` 17 GB, `psl-p1-smoke-20261213` 8.0 GB, `psl-p2a-20261213r2` 995 MB and smaller probes; `analysis/` 1.3 GB).
  - `~/oc01_stage1_artifacts`: **1.2 GB**.
  - **Total:** **~46.5 GB** (<1% of the 5 TB Google One quota, well under the 750 GB / rolling 24 h Drive upload cap).
- **Transfer cost:** Uploading from LaCie/local Mac to Google Drive over local broadband incurs **US$0.00 GCP egress**, and Drive API v3 calls are free within quota. Avoid pulling large payloads from GCS (`us-central1` internet egress ~US$0.12/GB, e.g. ~US$1.53 for the 12.76 GB TaCo `inputs.tar` already on LaCie) or exporting 15.8 GB Artifact Registry images (~US$1.90 egress) unless separately approved.
- **Licensing and privacy:** Owner-generated artifacts (videos, force traces, logs, metrics, trained checkpoints) are permitted for private owner-only archival. Third-party assets (TaCo / NVIDIA Isaac Sim private assets under NVIDIA terms, ContactWorld CC-BY-NC-4.0, SmolWAM/LIBERO/LeRobot checkpoints, OC01/RoboCasa data) must be checked per bundle against their license/storage terms before upload and kept strictly private. Skip redundant archival of public regenerable datasets (for example JW01, whose SHA-256 hashes are already recorded in `research/experiments/JW01/artifact_sha256.txt`). Keep raw credentials, billing exports and personal email addresses out of Git.

## Hold boundary

`rclone v1.76.1` is installed locally and `drive.googleapis.com` is enabled in
`predictive-state-learning`. No OAuth client credentials have been configured,
and no bulk migration, paid transfer or source deletion may proceed without
separate explicit owner approval.
