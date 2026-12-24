# Taco Vitasoy deployment result · 16 December 2026

**Engineering and demonstration criteria passed.** One native firm and one
native gentle Vitasoy rollout, 285 commands combined. The original task,
policy, controller, calibration, seed and observation boundaries were retained.
The campaign used the existing Compute Engine execution path.

| Task | Native outcome | Environment commands | Simulator time at success | Peak squeeze | Peak net applied force | Pad-contact boundaries |
|---|---|---:|---:|---:|---:|---:|
| Firm | Success, 8 consecutive placement boundaries | 139 | 6.983 s | 46.768 N | 7.272 N | 87 |
| Gentle | Success, 8 consecutive placement boundaries | 146 | 7.333 s | 26.747 N | 32.417 N | 92 |

The two-view and tactile videos independently decoded at 640×480, 139 and
146 frames respectively, 20 fps. Sampled frames and the final boundaries show
grasp, lift, transport, open gripper, and the carton supported in the basket.
Final pad force was zero in both records. Peak object lift relative to the
first measured transition was about 0.209 m and 0.225 m respectively. The
force measures use the native bilateral-pad decomposition reproduced by
audit.py. Firm had the higher squeeze peak, while gentle had the higher net
applied force peak. These descriptive differences are from one run per
instruction. Placement has no force threshold. Object integrity, general
force regulation and the causal contribution of tactile input were untested.

## Runtime and evidence

See the [artifact and offline review inventory](evidence_inventory.md).

Publication build 56aa2d24-8eae-484a-9dc5-2bdc1873cb0b completed in 40m17s.
The earlier default worker timed out on registry publication. Attempt 03
verified Isaac compatibility, checkpoint and norm stats, then failed on
a hostname lookup before any command. Attempt 04 reused its image and inputs,
adding localhost inside the network-isolated container. CUDA, hardware
Vulkan, Isaac checker, both checkpoint-backed zero-command requests and
independent artifact recovery passed. The firm result was recovered and
recomputed before gentle release.

The operator observed the completed terminal manifest before fetching the
gentle bundle. It restored final and deleted promptly. The gentle receipt
and exact-generation archive were independently recovered immediately after
teardown and scored offline. A local regression test now covers the
receipt-order race. Both task and environment-command counts are conserved.
No retry of either task.

Evidence on private LaCie at
Research/predictive-state-learning/runs/taco-vitasoy-01/session04.
Under recovered, each arm includes preview.mp4 at debug/exp_000,
force JSONL, measured.csv, result JSON, original action and observation arrays
and logs. force-and-motion.png and outcomes.json are recomputed by summarize.py.
Receipt hashes and generations link independently recovered archives. The
additional attempt 03 diagnostic evidence remains in session03.

All campaign VM and boot disks deleted. Reusable image and pinned inputs
remain private through 30 December 2026 11:51 UTC at latest. Campaign build
times were 50m and 40m17s. Allocated G4 time was at most about 9m57s and
19m55s from insert to deletion completion. At quoted rates, estimated
campaign gross including storage/transfer/operations and the full retained
window is approximately €3.80 at zero offset, within €25. Actual billing
and credit reconciliation remain separate.
