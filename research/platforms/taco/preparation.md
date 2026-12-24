# Taco Vitasoy preparation · 15 December 2026

Richard approved 3aaf9e3 including compatible alternatives. Both 0 firm and 1 gentle remain **unattempted**. No VM request, build or cloud staging, 0/600 commands, zero billed minutes, no paid operations submitted. No VM or disk listed on the final project check. Original $6 gross, one session and 90 billed minutes remain. No activity in the background.

**Permission hold.** [Isaac Sim 5.1](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/common/NVIDIA_Omniverse_License_Agreement.html) incorporates the [NVIDIA agreement](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-software-license-agreement/) and [Omniverse terms](https://www.nvidia.com/en-us/agreements/enterprise-software/product-specific-terms-for-omniverse/). Use entails affirming the customer has read and accepted them. Richard's earlier Isaac Gym acceptance was product-specific. Separate affirmative response requested before setting the acceptance flag. No acceptance recorded yet. [Hub terms](https://huggingface.co/terms-of-service) give users rights to public content through Hub services, subject to applicable notices. The pinned project explicitly documents fetching and serving these artifacts. Keep research copies private, preserve notices, verify inherited component terms and do not infer general off-platform redistribution rights. No public release. Only public source, metadata and checksums acquired so far.

**Alternative.** Project global GPU quota 1, Iowa Spot L4 quota 1. Dual L4 cannot fit. Cloud Quotas returned 1 for PREEMPTIBLE-NVIDIA-RTX-PRO-6000-GPUS-per-project-region and 500 GB for HDB-TOTAL-GB-per-project-region in Iowa. Compute lists g4-standard-48 in us-central1-b/c/f. Prefer full single 96 GB RTX PRO 6000 Spot, 180 GiB RAM, 200 GiB auto-delete Hyperdisk Balanced, gVNIC, no optional scratch. Use the same physical GPU 0 for both processes, cap JAX preallocation at 40% and verify actual peaks and hardware Vulkan. Do not copy the fractional G4 driver automatically. Verify full-GPU graphics driver, Blackwell CUDA/JAX compilation, shader support and provider lifecycle before release. Catalog and quota are not an allocation guarantee.

[Spot list](https://cloud.google.com/spot-vms/pricing?hl=en) $1.78458/h × 1.5 = $2.67687. [Disk](https://cloud.google.com/compute/disks-image-pricing) at $0.000109589/GiB-hour with baseline IOPS and throughput fits $0.05. Preserving the other $1.75 reserves yields $4.47687 pre-tax, $5.91 at the provisional 1.32 multiplier. Prefer local packaging and shorter runtime. Reprice including any mandatory attached storage, applicable conversion and VAT, staging and seven days soft deletion before commitment. No paid vWS or extra GPU. Stop if total cannot fit.

**Local checkpoint.** Private LaCie Research/predictive-state-learning/runs/taco-vitasoy-01/preparation contains the original client, pinned goals, model and asset metadata, files.json, test output and SHA256SUMS. Seven files independently rehashed. files.json SHA-256 d329962620ed15ca56da79602bfd460ea615394f650c84ab997d22c507909542. Correcting the original size estimate, the upstream lock total includes excluded paths. After exclusions 518 assets (6,148,908,941 B) plus 24 model files (6,605,980,836 B) are selected. Tokenizer and software separate. These are expected digests, no downloaded weights validated.

From this directory with PREP pointing to the private preparation directory, run the following local checks.

```sh
python inputs.py "$PREP" | cmp - "$PREP/files.json"
TACO_CLIENT="$PREP/client.py" TACO_GOALS="$PREP/goals.json" python -m pytest -q test_recorder.py
```

Seven tests passed after replacing Python 3.11-specific file_digest with streaming SHA-256 for the local older interpreter. Includes pinned client compilation with removable insertions, async and command copies, invalid inputs, corruption, partial termination, collateral displacement and an eight-boundary synthetic recomputation. No validation of simulator behaviour. The recorder writes exclusive events synchronously. Its timing overhead, output rate, real marker dimensions and actual SDK fields are untested. The offline goal audit uses configured pose midpoints, as in upstream.

After acceptance, resume the [deployment](deployment.md) with the G4 adaptation. Verify private handling, stage and verify each selected file, lock the offline runtime and integrate the existing exact-object worker, release and teardown controls before requesting a GPU. Generate the instrumented client from the pinned file with recorder.py, supply recorder on its import path and a new TACO_CAPTURE directory per case. Complete timing, periodic export, independent recovery and synchronized analysis integration. No inference, demonstrations or result claims yet.

## 15 December · approved resumption

Richard personally accepted the Isaac Sim and applicable Omniverse agreements and authorized the acceptance flag. Supersedes the permission hold above. Full G4 route approved at ad44fc7. Rechecked Iowa G4 Spot $1.78458/h, GPU quota 1 and HDB 500 GB, no live VM or disk. Concurrent acquisition on LaCie started with pinned SHA checks. Do not start a parallel acquisition. CPU build source contains only Dockerfile. Use tag taco01 for the build record and digest-only registry publication to avoid creating an immutable image tag. Reconcile elapsed costs before any GPU request.

### Private deployment checkpoint

Build 870fa4bf-ed43-42b3-8a16-3ca67915ed01, Iowa, started 22:51:56 UTC. Direct Cloud Build API using build/taco01-7e8f25882efb83b9.tar.gz generation 1797375032358594 after the CLI staging copy failed authorization before submission. No IAM change. Build timeout 3000 s. Check live status before any action. Original concurrent LaCie acquisition and subsequent resume stopped for severe I/O stalls. Partial files preserved. pack.py reads pinned metadata in B, validates each private scratch download, writes a single sequential uncompressed tar in R. Treat verified.tar as incomplete until successful exit, 542 logged members, independent archive verification and generation pinning.

bootstrap.py adapts the existing COS script. Bundle worker.py, guest.sh, recorder.py, audit.py and existing SmolWAM session.py, object_storage.py, recovery_gate.py and driver.py. Independent operator restore.py verifies generation, hash and safe extraction. Only release preflight after lifecycle and hardware checks and firm after verified recovery. Mock checks include stale release rejection and both gates. No live validation implied.

### 16 December · private packaging recovery

Build 870fa4bf failed on the last import after pip check passed. ACCEPT_EULA alone left an interactive Kit prompt. Richard accepted both agreements. Set [Python-specific OMNI_KIT_ACCEPT_EULA](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/install_python.html) in build 82b3ce2e-f2f1-40e5-81e7-5a8576e9ff55, build/taco01-e326b630ef07be42.tar.gz generation 1797376411582274. At $0.006/min, 22 plus 50 maximum minutes fit the $0.60 CPU reserve.

All 542 downloads individually passed. DO NOT USE LaCie verified.tar. Member 2 ad3df56640174462908bff74a60d9891 failed rehash. Independent tar extraction returned 984b1d168d9d88f356f286b1a3807db809fbbc98e362796acfad7e2476968cfb versus expected c2e3f0a947bd21563b0fad7e284eb0cc4e76d0a2a42ebecbafd326552ffaf705. Cause unresolved. Preserve file for diagnosis. Reacquire through stream_pack.py directly into private inputs/psl-taco-vitasoy-01/inputs.tar. Require complete pipe, length, MD5, generation and guest SHA validation. Recover outputs onto internal disk first. Require separate verified copy before removing cloud evidence. No GPU commitment until recovery path validated.

Replacement input stream passed 542 checks, GCS size 12759736320 and MD5 LH7xdjugeUVTjtKJ/VbOVQ== agree. Generation 1797377425787995, SHA256 d36b708d13f584bcb6b7fbfe80f3c28cf4b0eb16cb611ca2e62d1245c3f393af. Separate 16 MiB LaCie fixture passed. Build 82b3ce2e passed simulation imports then failed on unconditional pytest import at T2-VLA gemma_pytorch.py:3. Build 4cf3c866-247b-40eb-9247-9293e67dacc0 includes upstream frozen dev group (pytest 8.3.5). No GPU yet. 22 + 19 + 50 minutes × $0.006 = $0.546 before tax.

Build 4cf3c866 succeeded 00:23:24 UTC. 15,807,846,842 B taco@sha256:5a05c4c5502412ae10579fb2fd6708a623941ed2065f5c4327addb05c34a4ffa, supervisor generation 1797378852423834 SHA256 7c335d3c2b0d600765219f17e8cfdf3390f8ea3e3be330313a14840a1831333a. $5.91 reserved inclusive. One G4 allocated Iowa c at 00:25 UTC. Lifecycle verified, watchdog starts deletion at 01:52 before provider deadline.

### 16 December · terminal deployment failure

One Spot G4 in us-central1-c, insert 00:25:02 UTC, preempted 01:47:48, operation complete 01:48:00. No retry. Provider DELETE deadline 01:54. The operator session was interrupted before release and only resumed at 09:47. The independent watchdog was not responsible for teardown. No release issued. Bootstrap timed out waiting for the preflight release at minute 40. The allocation remained idle for about 43 additional minutes. Both tasks unattempted, zero commands. No evidence of policy or manipulation performance.

Restored preflight generation 1797381260713408. CUDA solve passed, capability 12.0, JAX GPU 0, Vulkan active, NVIDIA RTX PRO 6000 Blackwell 97887 MiB driver 580.178.04. Isaac checker log reported FAILED despite zero exit. Could not discover nvidia-smi on PATH although /opt/nvidia-bin/nvidia-smi worked. Headless GLFW and display warnings also present. Precise cause of overall verdict unisolated. Worker completed status denotes process exit only. Neither simulation nor checkpoint restoration qualified. No videos, force measurements or motion records.

Future prerequisites only if separately approved: expose driver utility on PATH, fail closed on checker text in both worker and operator, independently supervise recovery before launch and promptly terminate on failed gates or lost operator heartbeat. Never replay a stale release.

Five receipt-bound bundles (planned, two partial, preflight, final) independently restored and checked. Bootstrap generation 1797383102839505. Internal scratch and byte-compared LaCie runs/taco-vitasoy-01/session01. Original rejected input tar remains excluded. Verified empty run inventory for instances, disks, snapshots and addresses. Removed 16 exact GCS generations and untagged Taco digest. Rechecked no live matches. Soft deletion charged conservatively.

Estimate at zero credits, pending bills. 83 minutes × $1.78458/h plus 89 rounded build minutes × $0.006/min, $0.05 disk, $0.10 input storage including soft deletion, $0.03 registry and $0.20 operations/logs/small transfers, times 1.32 gives about $4.47 gross. No further allocation authorized.

### Replacement preparation · local only

The prior checker log proves missing bare nvidia-smi and shows a Vulkan-active RTX
device and headless display warnings. It does not isolate which checks affected
the aggregate verdict. Expose both PATH and /usr/bin, require one explicit PASSED
verdict and reject the missing-utility diagnostic. Worker and independent
operator enforce it. Each preflight opens a fresh native task reset, restores
the original checkpoint through the server and saves a validated first request,
response and boundary before any env.step. Tested locally with pinned source and
mocked lifecycle cases. GPU restore, renderer, actual verdict and sensor response
remain live checks. Service-manager setup must pass a local smoke test before
launch. No change to benchmark commands.

Local scratch and LaCie session01 retain pinned configs, manifest, tokenizer,
build sources, supervisor sources and recovered evidence. No exported runtime
image is present. Artifact Registry reports no Taco digest. The large LaCie
archive failed integrity and staging contains partial files. Cloud Storage still
lists the exact prior input generation under soft deletion. Prefer restoration
of 1797377425787995 within its retention window, with a new generation and
verified MD5, size and SHA. Otherwise salvage verified members and reacquire
only missing or mismatched members. Build once from the last successful source
if no verified image can be recovered. The corrections are mounted scripts.

At G4 Iowa Spot $1.78458/h, reserve $2.677 for 90 min, $0.30 for one 50 min build,
$0.05 disk, $0.15 staging, registry and retention, $0.30 recovery transfer and
$0.20 operations. At 1.32 for VAT and FX this is $4.86 gross zero offset. The
estimated US$1.53 residual leaves US$3.33 incremental authorization required.
This is a capped scenario using the previously qualified shape. Reprice before
commitment. No replacement GPU session or paid preparation authorized here.

The macOS launchd fixture finished independently of its submitting shell. All four mocked supervision and teardown cases also passed under launchd. Live GCP operator service configuration remains to be verified before an authorized launch.

### Replacement authorization and staging

Richard accepted 0dc177a and authorized one replacement session, US$9.33
cumulative gross, 90 replacement billed minutes and the same 600 commands.
Run ID psl-taco-vitasoy-02. Restored input from 1797377425787995 with matching
size and MD5, generation 1797415985641278. Guest verifies the original SHA-256
before extraction. Mounted supervisor generation 1797416035692148, SHA-256
200c393528177162e88b83e596bfec9dc7395714363e5e9ef57239d742b176ba.
Policy logs are now inside the evidence directory. Submitted the authorized
single rebuild from the identical last successful tarball, build
7a0f50fd-a11f-401c-9853-211eb5a2ff12 in us-central1. Check status and digest before
operator launch. Private scratch /tmp/psl-taco-vitasoy-02. Detached service
identity authenticated and listed Compute Engine inventory without exposing tokens.
No replacement GPU requested yet.

Detached launchd job psl-taco-vitasoy-02-operator waits for the build and validates price, subnet and both exact object generations before launch. The final mounted supervisor is bundle02-final.tar.gz generation 1797416102059953, SHA-256 6533ca773ca23568fa7b4b5ace3284f6cd5ab8b8c3f5514c3553ff40d6a32e9f. It corrects the bound on final evidence publication. Inspect operator.stdout, operator.stderr, operator-config.json and verified.json in attempt scratch. Never start a duplicate operator.

The separate launchd job psl-taco-vitasoy-02-recovery waits for the operator to
exit, confirms empty attempt inventory, restores receipts, compares the LaCie
session02 copy and removes exact attempt generations and the untagged image.
Check /tmp/psl-taco-vitasoy-02/finalize.stderr and finalized. If the collector
stops on an evidence error, preserve remote objects and resume read-only
recovery before removing them. No cloud deletion depends solely on job exit.

Replacement rebuild passed and published 15,800,641,602 bytes,
taco@sha256:58f4286660420d8d883dd49c663c018ae655e7335959a1643ead647a72fa736d.
us-central1-c rejected for capacity and left no resources. One VM allocated in
us-central1-b, private lifecycle verified. Provider deletion timestamp
12:31:22 UTC. Detached operator is supervising exact preflight, firm, gentle and
final receipts. Do not start a second operator or allocation.

### Replacement terminal disposition

**Engineering qualification failed. Both Vitasoy rollouts unattempted and zero
environment commands.** Isaac Sim compatibility verdict PASSED at 0.996 s.
Hardware Vulkan detected RTX PRO 6000, CUDA solve passed, capability 12.0 and
JAX used GPU 0. Orbax restored 6.5 GiB of checkpoint arrays in 2.35 s. Policy
construction then failed in the upstream OpenPI download helper because
get_cache_dir calls chmod on the read-only /inputs/cache. No first policy
response, Taco sensor qualification, trajectory, video or force result.
Native reset and execution were gated. This is operational evidence.

Local correction copies the staged tokenizer into the container-private writable
/tmp/openpi-cache and leaves the checkpoint and staged inputs read-only. Tests
passed locally. The correction has not run on GPU. Detached supervision recovered
bootstrap evidence and requested deletion at 11:11:52 UTC. Delete completed
11:12:20, under ten minutes from insert. launchctl submit had respawned the
operator on exit. The existing search directory blocked a second insert.
Removed the service and added an atomic operator-start guard. The detached
collector hit macOS removable-volume access restrictions. Completed the same
collection from the interactive context and byte-compared the duplicate.
For any future authorization, verify removable-volume access under the service
identity before relying on detached archival.

Five generation-pinned bundles plus bootstrap log, Cloud Build logs, VM
operations and staging records are in private LaCie
Research/predictive-state-learning/runs/taco-vitasoy-01/session02. No VM, disk,
address or snapshot left. Removed the exact live staging and run generations
and the replacement registry digest. Verified zero matching live objects.
Soft-deletion retention remains within the storage estimate.

Gross incremental estimate US$0.97, including 47.02 build minutes at $0.006/min,
9.94 GPU minutes at $1.78458/h and $0.156 for disk, storage, operations and small
transfers, with 1.32 VAT/FX factor. Estimated cumulative US$5.44 of US$9.33 at
zero credit offset, pending billing. Both allocated sessions are consumed.
No further allocation.

### €25 engineering allowance · funding verification pending

Richard authorized continued Taco engineering, sequential GPU replacements and
retention of reusable private artifacts during active work. Additional cap €25
gross from available credits. Keep the two original Vitasoy cases, the
600-command protocol and 90 billed minutes per allocation. Track task outcomes
across attempts and preserve failed qualifications. Obtain a scientific decision
before repeating a completed case or changing the policy or protocol.

Project predictive-state-learning has billing enabled on My Billing Account.
Owner reports approximately €200 available. CLI confirms the link and gross
alert but exposes no promotional grant ledger. No billing export is visible in
the project. Public terms establish continued eligibility for covered usage
after upgrade. They do not establish this account's coverage for the G4 Spot
SKU or associated charges. Use prior SKU-level credit offsets in Billing Reports
or owner approval for charges when coverage is uncertain. No new cloud spend
during verification.

Private input generation 1797415985641278 is still listed under soft deletion.
Restore this generation while available and verify size, MD5, generation and
guest SHA-256. The registry digest was removed after verified recovery. If no
image is available, submit one build from the retained successful source at
/tmp/psl-taco-vitasoy-02/runtime3.tar.gz, SHA-256
752cf5c3e8e02fdd2d2ec082e4af63a0576c28dfa2126d4eae0ca7efc5c8f0e1.
Reuse the resulting digest across engineering allocations. Mount the current
supervisor and private tokenizer cache correction. The local fixture copied
the tokenizer, changed permissions only inside the private cache and preserved
the original bytes and mode. Nineteen local checks passed.

Plan a 14-day maximum active retention window from restaging, with earlier
cleanup after verified deployment. Registry image around 14.7 GiB at
$0.10/GiB-month costs about $0.69 for 14 days. Regional Standard input around
11.9 GiB at $0.020/GiB-month costs about $0.17 over 14 live days plus seven
soft-delete days. Reserve €2 gross for build and retained payloads including
previously soft-deleted objects. Reserve €5 gross per next 90-minute Iowa Spot
session including disk, transfer and recovery under the last checked $1.78458/h
rate and conservative tax/FX multiplier. Reprice live before admission and
reserve the next full session against actual cumulative spend. Keep a single VM,
provider DELETE deadline, independent operator recovery and an interactive
or prevalidated service path to LaCie. Do not retain boot disks.

### Funded campaign launched · 16 December

Richard confirmed €25 additional gross regardless of credit offset. Credit
consumption and actual billing will be reconciled separately. No funding hold.
Attempt psl-taco-vitasoy-03. Restored prior archive to generation
1797421845041317. Size and MD5 matched. Guest verifies pinned SHA-256.
Bundle03 generation 1797421867191744, SHA-256
ba8074fa2cc1274934935168c53cd4f0c5a03f2391e68512143d44ad5b1df955.
One rebuild submitted from exact retained source, Iowa build
ddc729ba-8e44-4dfb-bc76-06fc63dfff06. Nineteen local checks passed.

Detached one-shot launchd job psl-taco-vitasoy-03-operator waits for the build,
validates admission and drives recovery gates. Private state and logs under
/tmp/psl-taco-vitasoy-03. Check operator.stdout, operator.stderr, verified.json
and inventory before any resumption. Never duplicate pending operator or GPU.
Reserve €2 for packaging and retention and €5 for the first bounded session.
Retain input, image and bundles through active development or 30 December
2026 11:51 UTC, whichever comes first. Archive run evidence to LaCie session03
after independent recovery. No authorized change to policy or task semantics.

### Funded campaign build disposition

Build ddc729ba-8e44-4dfb-bc76-06fc63dfff06 timed out at its 50-minute provider
limit. Dependency and import checks passed. Docker export took about 12 minutes.
The final digest publication step timed out after starting registry work.
Artifact Registry listed no Taco image manifest. The Cloud Build worker and
local image were disposable. GCE inventory shows no attempt instance or disk.
The detached operator stopped without a GPU request. No task ran.

Exact restored input and mounted supervisor remain private and verified. Keep
the recorded 30 December deadline. Logs and receipts are preserved in LaCie
session03. Estimate about €0.40 gross for 50 minutes on the standard worker,
plus active storage. Continue to reserve €2 for packaging and retention
against the €25 ceiling. Account-level credit application remains separately
unreconciled.

The one rebuild specified by Richard was submitted and timed out. A narrowly
scoped replacement can use the same validated source and digest-only registry
path with a 75-minute timeout and e2-highcpu-8 worker. Public Cloud Build
price $0.0156/min gives $1.17 maximum worker cost before VAT/FX and a €1.55
gross worker reserve. This targets export and registry CPU time and allows
publication headroom. It requires separate permission to exceed the one-build
instruction. No scientific or runtime dependency change needed for this retry.

### Publication recovery in progress

Richard requested continuation during the MLOps assessment. Proceeded with the
specific publication retry proposed after 2b640cf, using identical successful
source, E2_HIGHCPU_8 and 4500 s provider timeout. Build
56aa2d24-8eae-484a-9dc5-2bdc1873cb0b in Iowa. Capped worker estimate US$1.17
before VAT/FX. The existing one-shot launchd operator awaits publication and
uses the unchanged Taco path. Private /tmp/psl-taco-vitasoy-03. No migration.

Publication retry succeeded in 40 minutes 17 seconds. Registry image sha256:34cc70014a52b799c10732e515ea7c2c79d7a448f3d2bc912e987ba0ba3adaad, 15800652928 bytes. Retain the verified digest and pinned inputs during active development. Current operator began bounded sequential Iowa Spot requests at 13:47 UTC. Reconcile inventory before any alternate acquisition.

Attempt 03 passed Ubuntu/NVIDIA compatibility and restored arrays and
normalization with the writable private cache. Upstream policy server then
failed on socket.gethostbyname(hostname) for startup logging. No commands or
rollouts. Operator recovered bootstrap evidence and deleted the VM promptly.
Collected exact receipts and byte-compared archives on LaCie session03.
Attempt 04 reuses the same immutable image and exact inputs. The mounted
worker passes hostname localhost inside --network=none, preserving isolation.
All 19 local checks passed. Reserve €4.10 for prior spend and retention before
the next €4.86 bounded attempt, within €25. No rebuild or infrastructure migration.
