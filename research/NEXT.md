# Next action · 16 December 2026

**GCP workflow checkpoint.** The [quick start](platforms/gcp/QUICKSTART.md)
consolidates agent-independent development (`plan.py`), live artifact
resolution, cost estimation (`plan.py cost`), Batch GPU preflight specs
(`batch_g4.py`, [GPU plan](platforms/gcp/BATCH_GPU_QUALIFICATION.md)), draft
Cloud Workflows supervision (`workflows_batch_supervisor.yaml`,
[Workflows plan](platforms/gcp/WORKFLOWS_QUALIFICATION.md)), read-only
readiness checks (`check_readiness.py`), and Google Drive archival
(`archive.py`). Batch CPU qualification passed (`1216c` verified; `1216b`
cancellation ~165.4 s teardown, ~287.2 s total; all jobs/VMs/disks/MIGs/templates
and synthetic GCS probes deleted; ~US$0.012–US$0.015 estimated gross vs US$0.10
cap, billed unverified; see [CPU record](platforms/gcp/BATCH_QUALIFICATION.md)).
Google Drive archival (`psl-gdrive:predictive-state-learning`) is **complete and
verified** across 13,302 files (43.766 GiB, US$0.00 GCP egress, 0 SHA-256 diffs,
5 independent restore checks passed; see [archival policy](platforms/gcp/ARCHIVAL_POLICY.md)).
All LaCie and local sources remain untouched (LaCie safe to eject). OS Login
remains blocked for the consumer Gmail account (`104500187873672029196`, 0
POSIX/SSH keys); Batch GPU and Workflows remain unapproved. The existing
qualified GCE launchers remain available under their approval gates.

**TaCo deployment complete. P3 unselected.** Both original Vitasoy tasks passed
the native criterion, 285 commands total. Independent artifact recovery and
compute cleanup verified. Use the [result](platforms/taco/result.md) and
[offline inventory](platforms/taco/evidence_inventory.md). No repeat.

## Time-sensitive decisions

1. **18 December 06:00 UTC · ContactWorld registry.** Live tagged digest remains
   in the shared immutable repository. Richard must decide whether to approve
   the narrowly scoped [exception](platforms/contactworld/registry_cleanup.md)
   or explicitly revise the retention disposition. Preserve SmolWAM and TaCo.
2. **30 December 11:51 UTC · TaCo retention.** Record the expiry decision for
   the private digest and exact staged objects. Compare live inventory against
   the [artifact inventory](platforms/taco/evidence_inventory.md) before any
   cleanup. Both the Google Drive archive (`lacie/runs/taco-vitasoy-01/`) and the
   untouched LaCie archive are verified; preserve existing sources until
   explicit owner cleanup approval. No automatic expiry is assumed.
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
