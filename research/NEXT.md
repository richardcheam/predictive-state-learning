# Next action

Updated 2026-12-12. [Draft PR #13](https://github.com/richardcheam/predictive-state-learning/pull/13) contains the [P0 assessment](assessments/smolwam_p0_readiness.md), [P1 protocol](assessments/smolwam_p1_protocol.md), [cloud plan](assessments/smolwam_cloud_and_data.md) and [pre-P1 handoff](platforms/smolwam/README.md). Independent review accepted SmolWAM + LIBERO conditionally at `2742df0`. GAWM is out of scope. Use on-demand GCP G2/L4 if approved and eligible. Thunder requires separate approval.

## Current phase

The second independent review at `9157be0` is addressed in the validation hooks, durable receipts and deadline-aware driver. Local mocked checks are available. See the [GCP command sheet](platforms/smolwam/gcp_execution.md) for the one native x86 build and guarded VM sequence. No P1 run is queued.

[GCP readiness checks](platforms/smolwam/gcp_readiness_2026-12-12.md) followed Richard's billing upgrade and preparation authorization. Compute Engine, Cloud Quotas, Cloud Build and Artifact Registry are enabled. A project-only €4 alerts budget is active and counts gross spend. LaCie holds the permanent archive root and the quota/budget evidence. The Iowa cost estimate is US$3.13 pre-credit within the unchanged proposed US$5-equivalent envelope.

## Next decision

The [recovery record](platforms/smolwam/gcp_build_recovery_2026-12-13.md) confirms the second recovery attempt published the validated Linux amd64 image. Use its immutable digest. The two recovery attempts totaled US$0.11245 gross worker compute. Review registry retention by day 21. Local observations, logs and registry evidence are hashed on LaCie.

Existing Owner permissions cover IAP and project-side OS Login. The active external principal lacks the organization-level OS Login permission and has no POSIX profile or registered SSH key. Confirm an organization-eligible operator or an approved external-user path before provisioning. Richard must explicitly approve the GPU run. Verify actual IAP/OS Login, GPU/EGL, model loading and independent artifact recovery before the first episode. Prepare BigQuery ingestion after preserving actual results.

Training, architecture modification, large downloads, billable preparation and P1 execution remain paused pending explicit authorization. Round 50 is inactive. E01, WM01, OC01, LP01, LP02, JW01 and S07 remain archived, and the E01 held-out manifest stays sealed. O3 was not advanced. O1/O2/O4 remain recorded observations. PR #13 stays draft pending explicit owner direction.
