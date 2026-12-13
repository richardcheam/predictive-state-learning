# P2-A baseline capture completed · 2026-12-13

Attempt `psl-p2a-20261213r2` completed all 24 predeclared cases. **19 official successes and five behavioural step-limit failures.** No case was interrupted, errored or unattempted. This is a fixed exploratory sample. Prospective warning scoring and adjudication remain pending.

| LIBERO-10 task | Completed | Official success | Instructed completion | Step-limit failures |
| --- | ---: | ---: | ---: | ---: |
| 3 | 8 | 6 | 6 | 2 |
| 4 | 8 | 7 | 7 | 1 |
| 8 | 8 | 6 | 6 | 2 |
| **Total** | **24** | **19** | **19** | **5** |

## Predicate observations

The action index starts at zero after settling. Across trajectories that attained each predicate, the following ranges describe the first attainment. Each attainment count also matched the number true at the terminal state.

| Task | Predicate | Attained | First action index |
| --- | --- | ---: | ---: |
| 3 | Bowl in lower drawer | 8/8 | 133–142 |
| 3 | Lower drawer closed | 6/8 | 206–220 |
| 4 | White mug on left plate | 8/8 | 85–104 |
| 4 | Yellow-white mug on right plate | 7/8 | 209–226 |
| 8 | First moka pot on cooking region | 6/8 | 370–385 |
| 8 | Second moka pot on cooking region | 8/8 | 173–192 |
| 8 | Stove on | 8/8 | 0 |

Task 3's two misses retained the bowl-in-drawer predicate and never attained closure. The stove predicate was already true after settling on all eight task-8 starts. Both task-8 misses were placement-only failures, with no stove-only failures. The four-action persistence rule found zero confirmed predicate-loss events. Candidate stagnation windows are still unadjudicated. These traces identify which predicates went unmet in this sample. They do not establish why the policy did not attain them or whether its decoded predictions would have offered useful warning.

## Execution and provenance

The first authorized recovery request in Iowa c was rejected with a confirmed capacity stockout. Independent inventories were empty before proceeding. The second request allocated in Iowa a. The sequence stopped after that allocation. The worker reused supervisor generation `1797184485816424` (SHA-256 `3f0d1f1c5c39c74f82a2702eb9ac35247968d36b7b431a7e4f954ad2397e2126`), frozen image and staged input generation `1797123924460082`, with the existing private controls and a fresh 59-minute provider DELETE timestamp.

The hardware L4 EGL check passed with explicit NVIDIA vendor selection. CUDA and frozen-model preflight passed. The paired anchor matched controller actions and termination, with 520 actions in the instrumented run, 50.72 seconds execution and 1.59 seconds worker publication and restore. The gate projected 58 seconds per case and 319.4 MB of bundles including the anchor. The independent operator verified preflight generation `1797185427440541` and anchor generation `1797185426603770` before releasing evaluation.

## Runtime, recovery and budget

Scientific rollout time totalled 561.65 seconds, median 21.64 seconds per case, excluding model load and post-rollout decode. Median model load was 2.10 seconds. Preserved 493 query latents, including 469 full-horizon endpoints, for 49,473,536 uncompressed FP32 latent bytes. Independently restored and hash-verified **53 bundles** (223,234,611 compressed bytes) and the bootstrap log. Verified all 24 videos decode, trace and action alignment, and saved latent shapes, precision and finiteness. Archive receipt, predicate/action records, render evidence, both anchor paths, operational logs and checksum inventory are on LaCie under `runs/psl-p2a-20261213r2`. No reviewer packets or scores were distributed. Keep raw records, per-case outcomes, and this result away from assigned prospective reviewers.

The VM and boot disk were removed at 18:30:38 UTC, 1,743.931 seconds after creation. Independent instance, disk, address and snapshot inventories were empty. Estimated compute/disk cost is **US$0.349**. The all-in planning gate was US$1.2043 equivalent including prior staging, VAT, FX margin and retention. Based on recovered bytes, three months of incremental storage, estimated egress and reserved operations/logs, the post-run estimate is **US$0.522 gross equivalent** including VAT, FX margin and prior staging, with zero credit offset. Final invoice reconciliation is pending. [VM pricing](https://cloud.google.com/products/compute/pricing/accelerator-optimized) · [Storage pricing](https://cloud.google.com/storage/pricing)

No blinded scores or P3 intervention decision follow from this capture. The accepted comparison, censoring and reviewer assignment remain in the [execution handoff](p2_execution.md).
