# Q1 execution record · 15 December 2026

Richard approved [the protocol](qualification.md) at 99f7811912e956fb9acd33ef7055ccbedcb834d8. This record supersedes its pending-approval language. S2 sustained insertion remains failed.

Private folder on LaCie under Research/predictive-state-learning/runs/cw-peg-01/private/q1. Run psl-cw-peg-q1-01 in predictive-state-learning, existing P1 bucket under inputs/ and runs/ followed by this ID. Before resuming check insert operations, instance, disks, deadlines, receipts and local zone directories. Never duplicate a live or previously allocated run.

Reproduction order from that folder (scripts here). q1.py takes the S2 ff directory and selected/rows.npz. The four zero-based menus in lane order 68, 118, 137, 7 are 15/70/72/83, 7/30/95/98, 51/54/57/91, 41/54/76/87. All 372 archived boundary labels agreed with pose scoring. All 24 prefix goal embeddings agree exactly. Local validation passed nine tests across test_q1.py and test_contactworld.py including injected replay errors and release gating. Ruff F821 clean. No GPU validation at this checkpoint.

Bind bank.json to execution commit before staging with bank.npz and wrapper. Use make_startup.py --q1 and the original deployment digest. Independently restore planned via q1_restore.py RUN planned, verify provider lifecycle and run q1_restore.py RUN a aa --release only after both receipts and successful checks. Restore b bb c d guard final in order. Never release a mismatch. Only after full integrity run q1_result.py ../selected/rows.npz. Preserve interrupted evidence even if it cannot pass the scientific checks.

Limit one allocated L4, DELETE minute 44, 45 billed minutes, 7 passes, 868 lane commands, 7 endpoint batches, 1 GiB output. Same-day G2 reference $0.853624312/h. Protocol reserves $2.052 including tax/FX and contingency against $2.25 gross incremental with zero credit. Separate registry disposition unchanged.

## Launch record

Wrapper 926ac6a. Input SHA-256 30898c3a7f01625bde64b2500a75386a00b4aa54e3946a47b3999fb30977fef8 generation 1797330095429596. Supervisor SHA-256 f504233d08bd4322c30e75848b4708831f0f47a8b6f4cc5d14cdd0c80fa190c9 generation 1797330080447332. CRC32C matched both. Reused ContactWorld digest d2aecccf645a9dcb222c471b9010a5ea9f71f7721aff34e87964d1b529f1419b. us-east1-d stockout, no VM or disk, temporary subnet removal verified. Private zone folders contain requests and cleanup checks.

Six verified stockouts in order us-east1-d/b/c, us-west1-a/b/c. All six terminal, empty VM and disk inventories, temporary subnets removed. Seventh request allocated us-east4-c at 10:58:14 UTC, standard g2-standard-8 ($0.850829188/h from Google GPU pricing table). Verified private subnet, OS Login, identity, generations, digests, restart disabled, auto-delete boot disk and DELETE 11:42:00 UTC. No second allocation authorized.

## Terminal disposition · engineering interruption, scientific qualification inconclusive

First fresh process A settled four lanes at physics frame 59. During boundary 0 the audit failed before any prefix dispatch. A interrupted, AA/B/BB/C/D/guard unattempted. Four of 868 lane commands consumed (settling only), zero of seven endpoint batches, zero of sixteen endpoints. No release issued. No video finalized. No retry. Independent extraction checked all 19 archived boundary-zero array hashes and depth exactly against S2. This cannot certify prefix or duplicate future replay. No observed endpoint latent O, physical D, consequential pair, headroom, regret, guard comparison or utility verdict exists. No inference about prediction quality or tactile value follows.

**Cause and local correction.** My audit converted every gains entry with NumPy. In the pinned TacSL base controller (tacsl_base.py lines 296–309, 341–354) joint proportional, joint derivative and wrench proportional gains remain None under task-space impedance. They became scalar object arrays and failed the strict numeric digest at q1_replay.py:92. Inspection of NPY headers and pickle opcodes without deserialization confirmed the three null entries. All other 30 audit arrays passed the numeric digest. The local correction requires those exact inactive keys to be None, logs explicit Boolean markers and still checks all four active arrays with original dtype, value and shape. Unknown gain channels fail closed. Validated with recovered numeric fields and reconstructed nulls, never loading pickled objects. Ten local tests passed including malformed and missing active values, unexpected channels and numeric round trip. Ruff F821 clean. Correction never deployed. No tolerance changed.

### Sealed prospective rankings only

Letters A through D denote the ascending source rows above. Best first. Parentheses group ties. Persistence ties all four everywhere. Stock regularized order agrees with P throughout. Tied deployment choice uses lowest source row.

| Start | P | Recent response | Nominal and ICP | Energy | Hybrid |
|---|---|---|---|---|---|
|68|DBCA|DBCA|ACBD|ACBD|DBCA|
|118|CDBA|CABD|BDAC|BDAC|C(ABD)|
|137|BADC|BADC|CDAB|CDAB|BADC|
|7|ACBD|CADB|DBCA|DCBA|(AC)(BD)|

**Decision implication.** Only start 7 changes the first choice versus recent response. Hybrid versus recent mean regret improvement can therefore only equal (D7,C − D7,A)/8 and would require at least 0.40 difference to clear 0.05. If recent response is the strongest conventional ranker (including ties), identical orders at 68 and 137 preclude three strict agreement wins. If it is the strongest selector, three strict utility wins are impossible. Rival strength is unknown without outcomes. These facts constrain interpretation without replacing any gate. Preserve the [three-way diagnostic](qualification_sources.md#15-december--pre-decision-update). Recommend no intervention. If Richard prioritizes completing this qualification, the smallest next decision is a separately authorized corrected run of the identical sealed menu. No new starts or tuning.

### Recovery and cost

LaCie q1/verified.json records generations and SHA-256 for all nine staged or published objects. Planned, interrupted A and final bundles were independently recovered by generation and verified by SHA-256 (18,623, 269,397 and 1,073 bytes). Interrupted A SHA-256 9de9b20cdbaa756e855dfc2b84b1378cbb20eb108af538cf2e8feb0ac8095164. Keep original bootstrap.log, logging.json, a/runtime.log, audit00.npz, supervisor and bank private. The manifest source field identifies 926ac6a. The inherited git_commit field identifies earlier infrastructure and must not be used as Q1 code provenance.

VM deletion completed 11:06:31.676 UTC, 497.461 seconds after recorded start. Empty VM, disk and temporary subnet inventories verified. Nine generation-guarded temporary objects cleared after local integrity checks, both live prefixes verified empty. Registry and security unchanged. Incremental estimate **$0.39 gross** at zero credit, pending billing. Reserve 9 minutes × $0.850829188/hour, $0.01 disk, $0.08 image transfer, $0.02 data and recovery, $0.05 logs, storage and operations, times 1.35 as in [deployment](deployment.md). Remaining dollars confer no further allocation authority.

Review status · preserve original failed wrapper and records separately from the local correction. S2 gate remains failed.

## Replacement authorization · 15 December 2026

Preserve attempt one above. Replacement psl-cw-peg-q1-02 in sibling private/q1r2 uses the same bank.npz and decisions, fresh wrapper provenance, identical gates, 868 commands, seven passes and encoder batches, 44-minute DELETE and 45 billed minutes maximum. Existing estimated $0.39 plus at most $1.86. US east1/east4/west1 quote ≤$0.854/h, reserve $0.65 compute, $0.02 disk, $0.20 regional transfers, $0.15 recovery, $0.10 storage and operations, $0.24 contingency ×1.35 on total = $1.836 replacement, $2.226 cumulative. Zero credits assumed.

q1_fixture.py takes first attempt directory, original ff folder and selected/rows.npz. It used recovered boundary-zero fields, verified three nulls without unpickling, rejected omitted gain keys and exercised production audit, prefix, command, endpoint serialization, independent readback and analysis for all seven arms with archived inputs and mocked devices/encoder. Repeated static audit extras and tied endpoints are fixtures only. Ten unit tests and Ruff F821 passed.

Wrapper 2381a13, supervisor SHA-256 4370da61d019ed311a0460095a378e5301a088057ee1103e18a83714cd18ede4 generation 1797334950804783. Same inputs generation 1797334968333771 (new staging). Exact bank.npz equality and bank.json equality except source. Ten verified preallocation stockouts, eight temporary subnets removed. Eleventh request succeeded on existing private Iowa subnet. Independently verified supervisor and input references, worker identity, private IP only, OS Login, no restart, automatic boot disk deletion and provider deadline.

Both independent duplicate comparisons passed all prefix and continuation audits, including endpoints. Planned bank restored byte-identically. Operator release followed A/AA recovery. Additional evidence join is retrospective only.

## Final disposition

[Replacement result, all rankings, physical evidence and expenditure](q1_result.md). All seven passes completed and recovered. Insufficient headroom, consequential ranking agreement undefined. Preserve both archives. No scientific retry or P3 authorization.

## Owner close-out · 15 December 2026

Independent review accepted cfe0d03ff994b0602f30a1db7404b3b87ff31c66. Richard closes Q1 as a completed negative feasibility result. The fixed menu failed the headroom requirement. No conclusion on consequential ranking accuracy. No repeat, threshold change, menu extension or Q2. Retain the qualified visual–tactile sensing, planning, tested deterministic replay, branching, scoring and recovery assets. Keep S2 demonstration failure and the first Q1 interruption in the record.
