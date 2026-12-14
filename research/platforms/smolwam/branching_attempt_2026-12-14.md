# Branching feasibility attempt — 2026-12-14

**Capacity rejection before allocation.** The single authorized on-demand `g2-standard-4` request for `psl-branch-20261214r1` in `us-central1-a` returned `ZONE_RESOURCE_POOL_EXHAUSTED`. GCE insert operation `operation-1797209695883-6628d7d829267-9d93532e-783b59f1` finished with `resource_availability` at 00:55:00 UTC. No retry or provider substitution occurred. Exact-name and run-label inventories for instances, disks, addresses and snapshots were empty. Provider deletion settings were specified at request time, with DELETE at 01:38:54 UTC and automatic boot-disk deletion. There was no live VM on which to verify settings.

## Frozen evidence and verification

- Scientific manifest SHA-256 `d09e9286f35d5d41c3c1a99134e95f9f420c3c28f2c9a0c5c1ca8c5fc53ecece`. Timing amendment execution commit `31247b034d98f355f8f16650b818a11e80824f1d`. The timing amendment separates reset, settling, prefix replay, execution, inference and cached anchor uses. The 36 platform tests and 15 subtests passed after the amendment.
- Verified free global GPU and Iowa L4 quota of one, zonal G2 machine type, ready pinned COS host image, private Google access, existing staged input generation `1797123924460082`, and the frozen research image digest. The pre-request source check reconfirmed fixed delta OSC_POSE and symmetric translation bounds. No live controller, rendering, replay or independent scientific artifact recovery checks ran.
- Staged a 24,210-byte supervisor archive at generation `1797209670135878` with SHA-256 `1f01a599a3dfa0883f7e7e8ffff3f4b728b459f6af9fae6800e3a0b813de1cd9`. Independently restored it by generation and compared it byte-for-byte before requesting the VM. The archive, execution code SHA, request and operation records, cleanup inventories and per-start dispositions are hash-verified on LaCie under `runs/psl-branch-20261214r1`.

## Per-start dispositions and cost

| Task | Start 9 | Start 10 | Start 11 | Start 12 |
| --- | --- | --- | --- | --- |
| 3 | Unattempted | Unattempted | Unattempted | Unattempted |
| 4 | Unattempted | Unattempted | Unattempted | Unattempted |

Eligibility was not assessed. Zero simulator actions, model calls and branch judgments occurred. Native wins, attenuation wins, ties, cadence effects, oracle headroom and live execution timing are unmeasured. The capacity rejection has no scientific implication.

The request incurred **US$0 estimated compute and disk**. The only new retained cloud artifact is the small supervisor object. Its single upload, pinned read-back and three months of assumed storage amount to **less than US$0.001 gross equivalent** at standard Cloud Storage rates, with zero promotional offset. Invoiced costs have not been reconciled. The 45-minute G2 list-price compute scenario was US$0.53013 before tax and currency conversion. [G2 prices](https://cloud.google.com/products/compute/pricing/accelerator-optimized) · [Cloud Storage prices](https://cloud.google.com/storage/pricing)

The authorized allocation request is exhausted. A further provider or execution decision belongs to Richard. P2-A remains closed and P3 unselected.
