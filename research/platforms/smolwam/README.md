# SmolWAM + LIBERO handoff

The [P1 baseline](p1_result_2026-12-13.md) is complete. The [P0 assessment](../../assessments/smolwam_p0_readiness.md) and [original P1 protocol](../../assessments/smolwam_p1_protocol.md) record the source and experimental decisions. The [cloud and data plan](../../assessments/smolwam_cloud_and_data.md) describes the staged architecture.

## Reproduce an approved run

Use the [GCP command sheet](gcp_execution.md) with the verified immutable image, the pinned COS driver, and the same generation-qualified staged inputs. The private subnet and required OS Login configuration support headless execution. The operator verifies the provider deadline, private network and independent artifact recovery before releasing evaluation. Approved capacity retries and runtime limits are scoped to each execution. The frozen image is already built and validated. [Build record](gcp_build_recovery_2026-12-13.md)

Run local checks with `python -m pytest research/platforms/smolwam`. The driver delegates reset, controller, action-chunk execution, and termination to upstream, captures the actual executed actions and synchronised inference timings, and records the designated future endpoint. The accepted run used the NVIDIA-only EGL vendor selection after a hardware rendering check. Preserve all case dispositions and receipts and verify resource cleanup.

## Archive and analytics

The verified LaCie archive is under `/Volumes/LaCie/Research/predictive-state-learning/`. The P1 run directory contains the original recovered artifacts, checksums and a local demonstration. [P2 observations](p2_artifact_observations.md) are prepared from the preserved records. [BigQuery ingestion](analytics/README.md) remains outside execution and awaits owner approval.

## Prior infrastructure evidence

[Account readiness](gcp_readiness_2026-12-12.md) · [Headless access](gcp_execution_access_2026-12-13.md) · [Initial build failure](gcp_build_2026-12-13.md) · [Capacity and Storage failure](p1_capacity_retries_2026-12-13.md) · [TLS failure](p1_tls_stop_2026-12-13.md) · [TLS verification](p1_tls_validation_2026-12-13.md) · [Initial EGL failure](p1_egl_stop_2026-12-13.md) · [EGL correction](p1_egl_diagnosis_2026-12-13.md)
