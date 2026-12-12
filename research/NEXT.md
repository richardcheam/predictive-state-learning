# Next action

Updated 2026-12-12. [Draft PR #13](https://github.com/richardcheam/predictive-state-learning/pull/13) contains the [P0 assessment](assessments/smolwam_p0_readiness.md), [P1 protocol](assessments/smolwam_p1_protocol.md), [cloud plan](assessments/smolwam_cloud_and_data.md) and [pre-P1 handoff](platforms/smolwam/README.md). Independent review accepted SmolWAM + LIBERO conditionally at `2742df0`. GAWM is out of scope. Use on-demand GCP G2/L4 if approved and eligible. Thunder requires separate approval.

## Current phase

The second independent review at `9157be0` is addressed in the validation hooks, durable receipts and deadline-aware driver. Local mocked checks are available. See the [GCP command sheet](platforms/smolwam/gcp_execution.md) for the one native x86 build and guarded VM sequence. No P1 run is queued.

Read-only inspection verified an active project with billing enabled on an open linked account. Compute Engine, Cloud Quotas, Cloud Build and Artifact Registry are disabled. Credit grant terms and expiry still require the linked account console. Richard's previously reported status is Free Trial, €273.17 displayed credit and 90 days remaining. Public G2 zones in Iowa are a/b/c. Project quota and live capacity remain unverified. macOS detected no external 4 TB disk, so the proposed relative archive root awaits a mounted, identified volume. The estimate is about US$3.13 pre-credit under the unchanged US$5-equivalent total authorization envelope and two-hour deadline.

## Next decision

Confirm grant terms and expiry in Billing, and reconnect the external drive. Approve a billing upgrade if required, minimum service activation, one capped native build and P1 provisioning separately. Quota changes require separate approval if a shortfall is found. Require durable recovery, VM termination verification and the runtime preflight before the first episode. After preserving actual P1 outputs, prepare BigQuery ingestion of runs and episodes. MLflow, Batch and Terraform remain deferred.

Training, architecture modification, large downloads, billable preparation and P1 execution remain paused pending explicit authorization. Round 50 is inactive. E01, WM01, OC01, LP01, LP02, JW01 and S07 remain archived, and the E01 held-out manifest stays sealed. O3 was not advanced. O1/O2/O4 remain recorded observations. PR #13 stays draft pending explicit owner direction.
