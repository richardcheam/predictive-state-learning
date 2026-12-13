# Next action

Updated 2026-12-13. [Draft PR #13](https://github.com/richardcheam/predictive-state-learning/pull/13) contains the [P0 assessment](assessments/smolwam_p0_readiness.md), [P1 protocol](assessments/smolwam_p1_protocol.md), [cloud plan](assessments/smolwam_cloud_and_data.md) and [pre-P1 handoff](platforms/smolwam/README.md). Independent review accepted SmolWAM + LIBERO conditionally at `2742df0`. GAWM is out of scope. Use on-demand GCP G2/L4 if approved and eligible. Thunder requires separate approval.

## Current phase

The second independent review at `9157be0` is addressed in the validation hooks, durable receipts and deadline-aware driver. Ten local mocked checks pass. See the [GCP command sheet](platforms/smolwam/gcp_execution.md) for the headless guarded VM sequence. No P1 run is queued.

[GCP readiness checks](platforms/smolwam/gcp_readiness_2026-12-12.md) followed Richard's billing upgrade and preparation authorization. Compute Engine, Cloud Quotas, Cloud Build and Artifact Registry are enabled. A project-only €4 alerts budget is active and counts gross spend. LaCie holds the permanent archive root and the quota/budget evidence. The headless Iowa estimate is US$3.09 gross within the unchanged proposed US$5-equivalent envelope.

## Next decision

Richard authorized up to six additional capacity-only requests. The [retry record](platforms/smolwam/p1_capacity_retries_2026-12-13.md) records two clean stockouts (Iowa b/c) and a successful private allocation in Iowa a. Retries stopped on allocation. COS loaded the pinned driver, the frozen image was pulled and staged input hashes passed. The supervisor failed before live preflight because its first GCS upload attempted bucket-wide listing outside the worker's object-level grants. All 12 cases are unattempted. The VM was deleted and the absence of all related compute resources was verified. Evidence is hashed on LaCie.

The first private CPU probe verified production exact-object publication and recovery, duplicate rejection and the three expected IAM denials. Worker release polling failed on an unqualified Python name. The corrected second probe passed all checks, including consumption of the independently published release and publication of a terminal success record. Both probe VMs were deleted and cleanup verified. The second probe evidence is on LaCie under `runs/psl-storage-probe-20261213b`.

The [bounded P1 recovery](platforms/smolwam/p1_tls_stop_2026-12-13.md) encountered one capacity rejection in Iowa b and allocated a private L4 in Iowa c. Driver installation and the frozen image pull succeeded. The Cloud SDK bundled Python rejected the Storage HTTPS certificate chain during the first exact-object download and during attempted failure-log upload. Cloud Logging retained the tracebacks. The VM and its disk were deleted, cleanup was independently verified, and all 12 cases are unattempted. That allocation was terminal and no automatic retry followed.

The [TLS correction and production-equivalent COS proof](platforms/smolwam/p1_tls_validation_2026-12-13.md) passed, including certificate-validated Storage, independent release, final metadata, bootstrap logs and cleanup. Richard authorised a new bounded capacity-only sequence for attempt `psl-p1-smoke-20261213r3`. The zero-credit gross P1 reserve is US$3.32 before tax and conversion.

The [newest P1 allocation](platforms/smolwam/p1_egl_stop_2026-12-13.md) passed certificate-validated Storage, input integrity and model loading. It stopped before evaluation because Robosuite could not initialise a headless EGL device display. The failed preflight, bootstrap log and final case records are on LaCie. All 12 cases are unattempted. The VM and boot disk were deleted and cleanup verified. The exact graphics configuration failure remains open. Any further cloud execution requires separate approval.

The [working P1 baseline](platforms/smolwam/p1_result_2026-12-13.md) passed for attempt `psl-p1-smoke-20261213r4`. Explicit NVIDIA EGL vendor selection resolved the live rendering failure. The original smoke protocol completed all 12 episodes with 11 successes and one step-limit failure. Recovered and verified all videos, action records, the aligned forecast and diagnostic evidence on LaCie. The VM and disk were deleted and cleanup verified. The L4 allocation cost an estimated US$0.192 gross with disk. No P2 execution is queued.

Training, architecture modification and further cloud execution require separate approval. Round 50 is inactive. E01, WM01, OC01, LP01, LP02, JW01 and S07 remain archived, and the E01 held-out manifest stays sealed. O3 was not advanced. O1/O2/O4 remain recorded observations. PR #13 stays draft pending explicit owner direction.
