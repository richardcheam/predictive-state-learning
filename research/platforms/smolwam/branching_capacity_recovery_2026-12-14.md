# Branching feasibility capacity recovery — 2026-12-14

**Capacity search exhausted.** The six authorized sequential recovery requests finished in 380 seconds. Each returned a confirmed pre-allocation GCE stockout. No GPU session was allocated. Instance, disk, address and snapshot inventories for each request were empty. The final project VM inventory was also empty.

| Request | Run suffix | Zone | Provider disposition |
| --- | --- | --- | --- |
| 1 | r2 | us-central1-b | ZONE_RESOURCE_POOL_EXHAUSTED_WITH_DETAILS |
| 2 | r3 | us-central1-c | ZONE_RESOURCE_POOL_EXHAUSTED_WITH_DETAILS |
| 3 | r4 | us-central1-a | ZONE_RESOURCE_POOL_EXHAUSTED_WITH_DETAILS |
| 4 | r5 | us-central1-b | ZONE_RESOURCE_POOL_EXHAUSTED_WITH_DETAILS |
| 5 | r6 | us-central1-c | ZONE_RESOURCE_POOL_EXHAUSTED_WITH_DETAILS |
| 6 | r7 | us-central1-a | ZONE_RESOURCE_POOL_EXHAUSTED |

The local classifier initially paused on the first provider response because it recognized only the shorter stockout code. The completed insert operation explicitly confirmed `resource_availability` for the detailed code. Verified empty inventories before continuing within the original request window. Each request carried a fresh 44-minute DELETE deadline, auto-delete boot disk, required OS Login, private subnet, no external IP and unchanged scoped worker identity. Live deadline, controller, replay and artifact recovery gates were never reached.

The project has one free global GPU slot and regional quota in multiple regions. The only existing Private Google Access subnet is the reviewed `psl-p1-iowa` subnet, and the project has no Cloud NAT routers. The staged artifact bucket and registry are in Iowa. Other regions therefore could not run the frozen private bootstrap with the existing infrastructure. No other region was requested. Iowa G2 list pricing and same-region artifact staging assumptions kept the projected all-in amount under US$1.15 including prior overhead. [G2 prices](https://cloud.google.com/products/compute/pricing/accelerator-optimized) · [Storage prices](https://cloud.google.com/storage/pricing)

The existing supervisor generation `1797209670135878` was restored and compared byte-for-byte, with SHA-256 `1f01a599a3dfa0883f7e7e8ffff3f4b728b459f6af9fae6800e3a0b813de1cd9`. Its contained frozen manifest, startup and Storage-client hashes matched the prior attempt. Reconfirmed immutable image digest and input generation `1797123924460082`. No new artifacts were staged in cloud storage. The new operator read-back and retained prior 24,210-byte object leave cumulative computed staging and verification cost below **US$0.001 gross equivalent** under the same three-month retention assumption, with zero credit offset. Compute and disk were **US$0 estimated**. Billing remains unreconciled.

The 54 hash-verified files under `runs/psl-branch-20261214-recovery` on LaCie contain request records, immutable supervisor, operation errors, cleanup inventories and per-start dispositions. All eight starts are unattempted. Eligibility, native and attenuation outcomes, cadence contrasts, oracle headroom and live timings remain unmeasured. There is no scientific result from these rejections. P2-A remains closed and P3 unselected.
