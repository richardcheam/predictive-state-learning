# ContactWorld peg deployment · 15 December 2026

**Review correction · 15 December 2026. Engineering passed. Frozen demonstration gate FAILED (0/4 multimodal).** Both predicates had to hold at boundaries 28, 29 and 30. Insertion on 137 held only at 30 and on 7 at 27, 29 and 30. Both final successes stand. Offline S2 review and cleanup only.

**Engineering demonstration completed.** All twelve rollouts completed at 30 actions each. No behavioural retries. Four paired starts cannot identify the causal contribution of touch. No P3 decision.

## Direct observations

Each cell gives first joint-pose hit / first insertion-proxy hit, one-based. A dash means neither ever passed. All hits were also true at step 30. None passed at initialization. Recomputed every step from stored error arrays and four-keypoint means using the [frozen thresholds](../../assessments/contactworld_system.md).

| Dataset episode | Points + right field | Points only | Zero |
|---|---|---|---|
| 68 | — | — | — |
| 118 | — | — | — |
| 137 | 12 / 30 | 4 / 22 | — |
| 7 | 24 / 27 | — | — |

Joint hits held through termination. Insertion passed only at step 30 for multimodal 137, at 27 and 29–30 for multimodal 7, and at 22–24 and 27–30 for points-only 137. Simultaneous demonstration pose agreement can precede seating by many steps. The insertion proxy does not prove retention. No causal account of failures. No physical robot or durable memory claim.

Initial post-settle hand and plug positions and quaternions matched exactly across arms. Only the first of 30 corresponding CEM noise tensors matched across the two checkpoints. Different learned weights, latent dimensions and realized draws confound a modality attribution. Native simulator fields and privileged pose diagnostics limit transfer claims. Measured scene gravity z ≈ −3.81 and plug rigid-body flags 1. Do not infer ordinary terrestrial gravity.

## Execution and integrity

[Runtime receipts](README.md) detail the failed builds, availability search and three same-instance corrections before release. Staged manifest revision f273af0 identifies the inputs. Executed wrapper source 0428a8d, not the staging commit. Exact capture supervisor and input generations in the receipts. No image, physics, task or controller changes. The interrupted EGL initialization consumed four settling steps, the final preflight eight lane steps including one four-lane CEM query. Together with 372 evaluation lane steps this exhausts 384. No remaining authorization.

| Arm | Instrumented seconds including setup | Setup | Mean planning batch ms | Mean step batch ms |
|---|---:|---:|---:|---:|
| Multimodal | 51.77 | 46.54 | 31.7 | 115.0 |
| Points | 51.42 | 46.46 | 25.6 | 113.7 |
| Zero | 50.58 | 46.55 | — | 113.9 |

Timers start after imports and model creation. These are host timings, not isolated GPU kernel times. Memory samples do not bound transient device or cgroup peaks. No full resource profiler or independent contact-force ground truth. UUID matched Vulkan and NVIDIA L4 with standard COS driver 580.178.04. Measured GPU PhysX pipeline, changing right fields on all lanes, nonconstant depth, video and point geometry. Offline verification checked all videos, numeric finiteness, action selection, cost-component sums and aligned next encodings. Later horizon predictions do not have matched realized controls.

## Private evidence and operations

LaCie Research/predictive-state-learning/runs/cw-peg-01/private/execution/recovery/us-east1-d/evidence-capture contains six generation-pinned bundles (37,259,316 bytes), receipts, bootstrap, independent audit, twelve evaluation videos, four preflight clips and eight first-query panels. SHA256SUMS digest 92df6912834bdb111e43c1397de402e1724c564ec4bab9e9a6f2f958d4dda945, all 412 entries reread. The manifest uses one space, insert a second before using shasum -c. Parent, evidence-smi and evidence-egl contain earlier failures. Keep all private. TacSL agreement coverage remains unresolved.

After four cumulative stockouts the single us-east1-d g2-standard-8 ran from 08:59:37 to deletion complete 09:22:06 UTC, 22m29s. Original DELETE deadline 10:58:23 UTC never moved. Inventories confirmed no VM, disk or temporary subnet. Operation history and recovery scripts are in the private parent. No queued launch.

Estimated reserve $1.20 gross, no credits or invoice claim. Includes $0.51 previous build and retention reserve plus 24 minutes at [South Carolina $0.853624312/h](https://cloud.google.com/products/compute/pricing/accelerator-optimized), $0.01 disk, $0.08 [registry transfer](https://cloud.google.com/artifact-registry/pricing), $0.02 [input and recovery transfer](https://cloud.google.com/storage/pricing) and $0.05 logs and operations, multiplied by 1.35 on incremental spend and rounded up. Private transient storage must be cleared by 18 December 06:00 UTC under the approved retention policy. No automated expiry assumed.

## 15 December · Superseding cleanup record

[Offline S2 diagnostics](s2.md) and original evidence retained on LaCie. Under private/execution/recovery/us-east1-d/cleanup, verified.json records each of 40 objects with generation and local SHA-256. Matched local CRC32C and size, including the reassembled input's previously verified digest and pinned generation. Generation-conditional removals completed. Subsequent inventories found no live ContactWorld build, input or run objects. Seven-day soft retention applies. VM, disk and temporary subnet inventories clear.

**Registry exception.** Exact digest deletion including cwpeg03 failed with FAILED_PRECONDITION. Repository psl-smolwam has immutableTags true and also holds the earlier SmolWAM image. [Google's repository policy](https://docs.cloud.google.com/artifact-registry/docs/repositories/update-repo-settings) prevents deleting a tagged image. Do not remove the shared repository or relax immutability without explicit security approval. No automatic expiry. The planned 18 December 06:00 UTC deadline remains at risk. Seek a supervised exception for the single digest with an exclusive change window and immediate verification of restored protection and unchanged SmolWAM digest.

Project BigQuery metadata listed only psl_research with runs and episodes. No available billing export. $1.20 remains an estimate through planned retention. For any time beyond that, conservatively reserve up to 7.025 GiB × [$0.10/GiB-month](https://cloud.google.com/artifact-registry/pricing) × 1.35 ≈ $0.95/month gross or $0.032/day for the image, ignoring deduplication. No ongoing retention approval implied. Reconcile actual build seconds, VM, disk, regional transfers, soft storage, registry and tax/FX from billing when accessible. Append the reconciliation separately and preserve original estimates.
