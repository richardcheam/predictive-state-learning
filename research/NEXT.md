# Next action · 17 December 2026

**GCP workflow checkpoint.** The [quick start](platforms/gcp/QUICKSTART.md)
consolidates agent-independent development (`plan.py`), live artifact and
bundle verification (`plan.py artifact taco --check-remote`), cost estimation
(`plan.py cost`), least-privilege IAM ([IAM.md](platforms/gcp/IAM.md)), Batch
GPU preflight specs (`batch_g4.py`, [GPU record](platforms/gcp/BATCH_GPU_QUALIFICATION.md)),
Cloud Workflows supervision (`workflows_batch_supervisor.yaml`,
[Workflows record](platforms/gcp/WORKFLOWS_QUALIFICATION.md)), read-only
readiness checks (`check_readiness.py --strict`), and Google Drive archival
(`archive.py`).
- **IAM & Cloud Workflows live qualification (PASSED):** Created key-free
  `psl-workflows@predictive-state-learning.iam.gserviceaccount.com` with
  project `roles/batch.jobsEditor` + `roles/logging.logWriter`, `psl-worker`-only
  `roles/iam.serviceAccountUser`, and conditional `runs/*/receipt.json`
  `roles/storage.objectViewer`. Live supervisor `psl-batch-supervisor-qual`
  (`000005-e62`) passed policy guardrails (`maxRetryCount != 0`, unauthorized
  machineType), async disconnect recovery & independent SHA-256 verification
  (`wfok01`, `5bc7497c...`), `409` duplicate mismatch rejection and match
  reconciliation, narrow `receipt.json` read + `403` `result.json` block,
  supervisor-interruption operator takeover (`wfcancel01`, `128.20 s`),
  non-blocking `http.post` `execution_deadline_exceeded` (`wfcancel02`,
  `166.20 s`), and `queue_deadline_exceeded` (`g4-qual-01`, `37.27 s`).
- **Bounded TaCo G4 Batch preflight (`psl-batch-g4-qual-01`):** Admitted to
  `SCHEDULED`, hit `ZONE_RESOURCE_POOL_EXHAUSTED` (`g4-standard-48` Spot
  stockout in `us-central1-{b,c,f}`), auto-cancelled at `300 s` queue cutoff
  with `runDuration: 0s` (`$0.00` GPU/VM spend) and stopped cleanly per policy
  without repeat GPU allocation or rebuilds. Batch G4 runtime/driver checks
  remain unverified inside Batch; qualified GCE COS launchers remain available.
- **Inventory, budget & Drive archive:** `check_readiness.py --strict` passed
  (`0` instances, disks, MIGs, templates, Batch jobs, pending ops, Workflows).
  Cumulative estimated gross spend across this assignment ~US$0.03 of US$2.00
  cap (billed unverified). New qualification evidence (41 files, 172,985 B)
  audited and restore-checked on `psl-gdrive:predictive-state-learning/evidence/qualification-2026-12-17/`
  alongside prior 13,302-file migration (LaCie/local untouched). OS Login
  remains deferred for consumer Gmail (`104500187873672029196`).

**TaCo deployment complete. P3 unselected.** Both original Vitasoy tasks passed
the native criterion, 285 commands total. Independent artifact recovery and
compute cleanup verified. Use the [result](platforms/taco/result.md) and
[offline inventory](platforms/taco/evidence_inventory.md). No repeat.

## Time-sensitive decisions

1. **18 December 06:00 UTC · ContactWorld registry.** Live tagged digest remains
   in the shared immutable repository. **Recommendation:** approve a bounded
   14-day retention extension (to **1 January 2027 06:00 UTC**, ~US$0.44 gross at
   existing $0.95/mo upper estimate) rather than rushing an `immutableTags`
   toggle window before P3 selection concludes. Preserve `smolwam` and `taco`.
2. **30 December 11:51 UTC · TaCo retention.** **Recommendation:** extend
   retention of pinned `taco@sha256:34cc70...`, `inputs.tar#1797421845041317`,
   and `bundle04.tar.gz#1797429822679277` through active P3 prototyping (review
   again 28 December) so GCE/Batch GPU work avoids rebuild/restage cost. Keep
   Google Drive (`lacie/runs/taco-vitasoy-01/`) and untouched LaCie intact.
3. Review draft PR #18 and reconcile the [stack](HANDOFF.md#merge-sequence)
   only after separate exact-head approvals. #16 and #17 remain draft.

## Next research decision

Review the two TaCo demonstrations and existing evidence offline. Select a
consequential physical capability and establish behavioural relevance and
strong baseline headroom before proposing a new experiment. Use the
[strategy](strategy.md) and [component registry](component_registry.md).
P1, P2-A, SmolWAM branching, ContactWorld Q1, Route B and AnyGoal development
remain closed. The AnyGoal evaluation split and P2-A reviewer package stay sealed.

The [GCP execution-mode recommendation](platforms/gcp_execution_modes.md)
is accepted as direction for planning. Retain the current Compute Engine
path. Private interactive access depends on OS Login eligibility. Batch and
Workflows qualification require separate authorization. No new experiments,
training, allocation, migration, architectures, security changes or merges
are part of this handoff. See [HANDOFF.md](HANDOFF.md).
