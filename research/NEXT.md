# Next action

Updated 2026-12-12. [Draft PR #13](https://github.com/richardcheam/predictive-state-learning/pull/13) contains the [P0 assessment](assessments/smolwam_p0_readiness.md), [P1 protocol](assessments/smolwam_p1_protocol.md), [cloud plan](assessments/smolwam_cloud_and_data.md) and [pre-P1 handoff](platforms/smolwam/README.md). Independent review accepted SmolWAM + LIBERO conditionally at `2742df0`. GAWM is out of scope. Use on-demand GCP G2/L4 if approved and eligible. Thunder requires separate approval.

## Current phase

The second independent review at `9157be0` is addressed in the validation hooks, durable receipts and deadline-aware driver. Local mocked checks are available. See the [GCP command sheet](platforms/smolwam/gcp_execution.md) for the one native x86 build and guarded VM sequence. No P1 run is queued.

[GCP readiness checks](platforms/smolwam/gcp_readiness_2026-12-12.md) followed Richard's billing upgrade and preparation authorization. Compute Engine, Cloud Quotas, Cloud Build and Artifact Registry are enabled. A project-only €4 alerts budget is active and counts gross spend. LaCie holds the permanent archive root and the quota/budget evidence. The Iowa cost estimate is US$3.13 pre-credit within the unchanged proposed US$5-equivalent envelope.

## Next decision

The owner obtained the global quota increase. Authenticated checks show one unused global GPU and one unused Iowa L4 allocation. The project is linked to My Billing Account, which Richard verified holds the available €273.17 replacement Welcome credit through March 13, 2027. Exact G2 credit coverage remains unclear. Confirm it with Billing Support or explicitly authorize the applicable stage using the full pre-credit estimate. Apply the prepared dedicated IAP/OS Login path after credit confirmation; the default network currently permits public SSH/RDP. No staging resources or native build were created after the quota stop. Validate the registry image and independent artifact recovery before the first episode. P1 provisioning needs separate approval. Prepare BigQuery ingestion after preserving actual results.

Training, architecture modification, large downloads, billable preparation and P1 execution remain paused pending explicit authorization. Round 50 is inactive. E01, WM01, OC01, LP01, LP02, JW01 and S07 remain archived, and the E01 held-out manifest stays sealed. O3 was not advanced. O1/O2/O4 remain recorded observations. PR #13 stays draft pending explicit owner direction.
