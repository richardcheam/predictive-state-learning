# ContactWorld private build · cwpeg01

One submission consumed. Query us-central1 build `a3f1ea1d-9acc-4423-a65e-fe8caf41293d`. Do not resubmit. See [deployment record](../../assessments/contactworld_execution.md) for private paths, restrictions and scientific limits. No simulator, code from third parties, datasets or weights in this directory.

These are build receipts and original qualification scripts. Source root contains check.py, check.sh, inputs.sha256 and private component archives. Dockerfile, Python interpreter tarball and both locks go in runtime/. CPython standalone 3.8.18+20240224 Linux x86_64 install_only. The private local build/clean.py packaged the inputs. The first large archive written directly to LaCie failed gzip validation. Authoritative source regenerated on internal scratch, private member hashes revalidated before staging. Uploaded 557,206,549 bytes under build/cwpeg01-936e6512ab84b1c124bd3bc113056550fa3af6127e941aacaacb110fd19a877b.tar.gz. Composite object had no MD5. CRC32C G0wcRg== matched the local file. Build request pinned generation 1797288383067800. Private build/request.json and operation.json record submission. Confirm completion and cleanup before closing.

## 15 December 2026 · Build failure and isolated local correction

Original submission files are at `da87533`. The current Dockerfile and matching inputs.sha256 include a correction for a **future** submission only. Never reuse the failed source generation. Repackage with the corrected runtime/Dockerfile, regenerate and verify the inventory, use a unique tag and stage create-only only if authorized.

- Build failed in Docker step 0 after 385.917 s (22:46:49.229–22:53:15.146 UTC on December 14). Nine source wheels built. pysdf 0.1.9 failed C++17, 14 and 11 probes with clang++. No offline simulator checks or registry publication. Peak build worker memory utilization 13.96%. No live hardware results.
- Reproduced locally under Docker linux/amd64 emulation, Ubuntu 20.04, same standalone CPython 3.8.18 and bootstrap lock, Eigen and g++ 9.4.0. Python sysconfig selected clang++ absent from that environment. After a local APT certificate setup issue, used a trusted CA with verification enabled. The locked pysdf sdist failed identically with defaults and passed with CC=gcc, CXX=g++ and LDSHARED="g++ -shared". Wheel installation and import of SDF succeeded. No dependency change. This comparison isolates compiler selection, without qualifying the full CUDA image.
- Private build/ artifacts include result.json, log.json, log.txt, diagnostic/local.sh and diagnostic/gcc.log. SHA-256 of result.json is `71095856e0c1445b80452425068c43dd74effd84223e8342c3816a99b7c8b82e`, log.json `63c16699ac3d6e3f0233fd766d4170e451315eab884774aad8617acc1a813834`. Numbered preserved/ blocks read back to the original source SHA-256. No other archived materials removed.
- Verified one failed build and no published contactworld image, instances or disks. Removed only this transient staging generation under a generation guard after independent preservation. Active lookup 404. The bucket retains the soft-deleted composite until 2026-12-22 00:51:24 UTC. Including 12 temporary components the soft-deleted total is 1,114,413,098 bytes.
- Gross estimate at zero offsets, pending billing. [Build](https://cloud.google.com/build/pricing) 385.917 s × $0.006/min ≈ $0.0386. [Iowa storage](https://cloud.google.com/storage/pricing) ≤1.04 GiB × 171 hours × $0.000027397 ≈ $0.0049. Allow $0.005 for operations and logs, then 35% tax/FX reserve. Round up to $0.07 consumed, $5.93 remaining. One additional build at most 30 minutes would add $0.18 compute before reserves. Even reserving a further $0.30 gross, the prior $4.76 planning envelope plus both allowances totals $5.13, below $6. No retry submitted.

## 15 December 2026 · Replacement build

Authorization supersedes the earlier one-build limit. The second submission `b83a6737-5f29-4481-86ab-5435a9787d82` in us-central1 uses the GCC correction at 0bf0995 and no dependency changes. Source SHA-256 `ee2022020e1860af6b863f8e55217ae4d6aa792e1ebd6a2300c799195c14227d`, 557,206,562 bytes, generation 1797312417311434, CRC32C /LW4KA== verified. Private receipts in build2/. Never duplicate this submission.

### Local runtime preparation

- Private selected/rows.npz SHA-256 `d1c98a8d7c781b60848b8b4ac5aa85e019dc7eb304a3c4e22672bb862dbe1175`. Stream the ordered dataset from parts/ to prepare_rows.py as in the private selection/rows.py run. Use the same offline amd64 Python 3.8.18 image with NumPy 1.23.3, numcodecs 0.12.1, the selected.json, ends.0 and data_meta.json from selection/, and a writable /out. Verified the full dataset hash again and retained only start/goal data plus all 11,728 action rows.
- Private validate/export.py uses sandboxed weights-only loading. Numeric tensor exports compared exactly to source. selected/ff.npz SHA-256 `b31b3ce7b0bc5110914bb6e08c0271f4261d65ab24ac9be27b94f16c040d2ca3`, pc.npz `7934429daf3a6149e3fb87a289fed84f76d3a8c65d326e3e58c43aeee002f2b5`. Restricted impedance-table load passed for the pinned fork copy. No model or physics changes.
- Development scripts in this directory are pending live qualification. Capture observes the original planner without issuing additional queries. The local synthetic model test with upstream planner matched both output command and generator state. Two repository tests passed including invalid launch boundary and observation rejection. The preflight process requires a separate independent release and each arm has four lanes. No preflight or scientific GPU calls yet.

### Submission 2 disposition

Build 2 ran 842.045 seconds. All ten source wheels including pysdf built, dependency installation and pip check passed, and the ephemeral image was constructed. Offline check step 1 failed with exit 126 before reading check.sh. No published image. Logs in private build2/log.json (SHA-256 30b4b112f0606d929f465c3d67b267cd0dd00de3ecdb83ba6ad7a62fdc095fe0) and result.json. Source preserved and independently rehashed as numbered blocks. Removed only the transient source generation and confirmed active lookup returned 404. Seven-day soft retention included. Reserve $0.14 gross for this attempt ($0.0843 compute plus $0.005 storage and $0.01 operations/log allowance, 35% uplift rounded up). Combined reserve $0.21, leaving $5.79. Even $0.30 more plus $4.76 for the complete original plan fits at $5.27.

Local Ubuntu amd64 reproduced the failure with the source UID 501 and mode 0700 after removing DAC override. The restricted receiver cannot read these files. Separate extraction test showed failure restoring embedded UID 1000 with all capabilities dropped. Normalize only the outer package headers to root ownership and owner-read mode 0400. Use GNU tar --no-same-owner on nested archives. Keep the read-only mount, network isolation and dropped capabilities. No source, dependency, model or contact changes.

### Submission 3 · no further build authorized

The repackaged archive passed exact file checks, extraction, patch overlay, lookup digest, native dependency resolution and Python syntax validation locally in an isolated Linux amd64 container without capabilities. This did not test the actual CUDA image imports. See private build3/validation.log. Final authorized Iowa job `33432d2b-78e9-4ce1-b502-4627b7db4f4d` (tag cwpeg03) uses source generation 1797313432358356, SHA-256 `f2af424a7d5b77995abad46c721eebbecce471f8c58d75f4d416bc3a2ea4eda0`, 557,206,443 bytes, CRC32C b2FKWw==. The submission request overrides the original tag in the private job JSON. Keep all earlier evidence.

### Runtime published, 15 December

Submission 3 passed in 1,036.148 seconds. CPU-only checks passed including Python 3.8.18, Torch 2.2.0+cu118, NumPy 1.23.3, planner, task, TacSL SDF interfaces, Zarr round trip and x264. Registry confirmed contactworld@sha256:d2aecccf645a9dcb222c471b9010a5ea9f71f7721aff34e87964d1b529f1419b (7,542,934,060 bytes registry, 14,807,190,016 bytes linux/amd64). LaCie private/build3/log.json SHA-256 6d509c635a57bd1b7b876f3b514880ac008cde1acd38aa88076105f05d609ef5. Transient source removed by exact generation, live GET 404. $0.104 build compute plus $0.015 staging/log allowance with 35% uplift rounds to $0.17, $0.38 cumulative reserve. Even adding the entire $4.76 plan including duplicated build allowance gives $5.14 under $6.

### 2026-12-15 · Pre-allocation rejection

Private LaCie Research/predictive-state-learning/runs/cw-peg-01/private/execution/ contains the exact startup, package, launch script, generations, VM metadata snapshot during rollback, provider receipts and quota evidence. CPU-qualified input from f273af0 staged create-only at inputs/psl-cw-peg-01/ in the existing private bucket. CRC32C matched both uploads.

| Object | Generation | Bytes | SHA-256 |
|---|---|---:|---|
| inputs.tar.gz | 1797314557702330 | 541806568 | 30898c3a7f01625bde64b2500a75386a00b4aa54e3946a47b3999fb30977fef8 |
| supervisor.tar.gz | 1797314563683599 | 16595 | edf877ba37c1dc404b659df267d7c01a41394b06865975ef8562c2f1bcf42a1f |

Readback of concatenated preserved/part-* matched the input digest. Launch metadata validation passed. Single standard g2-standard-8 request psl-cw-peg-01 in us-central1-a with private Iowa network, required OS Login, restart off and auto-delete boot, DELETE at 08:01:55 UTC. Operation operation-1797314577478-662a5e8f0b533-3c856c8f-1f8926b8 finished at 06:03:28 UTC with ZONE_RESOURCE_POOL_EXHAUSTED. final.json SHA-256 056bef4866e5849cee88414370629c51640e63db9acfc0efc0f0cb641b3aebd0. STOPPING observed during rollback. After DONE both project VM and disk inventories empty, Iowa SSD and L4 usage zero. No retry. Preflight and all four starts per FF, PC and zero arm unattempted. No behavioural result.

Reserve $0.13 gross for staging and up to 72 hours' retention (7.03 GiB registry at $0.10/GiB-month, ≤$0.02 for objects including soft retention and operations, 35% uplift). With builds $0.51 total estimated reserve, no GPU use observed, billing pending. Reuse only after authorization and fresh verification. Remove only this run's transient registry digest and two exact staged generations by 2026-12-18 06:00 UTC. No automatic cleanup scheduled. Preserve private local evidence.
