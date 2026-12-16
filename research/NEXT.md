# Next action · 16 December 2026

**GCP workflow checkpoint.** The [quick start](platforms/gcp/QUICKSTART.md)
has local native development plans, live read-only artifact resolution,
qualified private Batch CPU execution/cancellation and disabled MCP examples.
Batch CPU qualification passed (`psl-batch-probe-1216c` verified; `1216b`
active-task cancellation measured ~165 s teardown, ~287 s admission-to-terminal;
all jobs/VMs/disks/MIGs/templates and all five live synthetic GCS probe
objects deleted; ~US$0.012–US$0.015 estimated gross against US$0.10 ceiling,
billed unverified). See the
[qualification record](platforms/gcp/BATCH_QUALIFICATION.md). Do not repeat
CPU fixtures. For long-term archival, `rclone v1.76.1` is installed locally and
`drive.googleapis.com` is enabled in `predictive-state-learning`, pending
Console OAuth Desktop client setup and separate migration approval per
[archival policy](platforms/gcp/ARCHIVAL_POLICY.md). IAP development still
requires an eligible OS Login identity; Batch G4 and Workflows require separate
authorization. The existing qualified GCE launchers remain available under their
approval gates.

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
   cleanup. Keep the verified LaCie archive until Google Drive migration and
   independent restore verification are approved and complete per
   [archival policy](platforms/gcp/ARCHIVAL_POLICY.md) (no bulk migration,
   API activation, paid transfer or source deletion without separate approval).
   No automatic expiry is assumed.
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
