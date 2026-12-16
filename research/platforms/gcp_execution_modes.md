# GCP execution modes and migration assessment

16 December 2026. Documentation and source audit. No migration or cloud
qualification was run for this assessment. The active Taco recovery continues
on its existing private Compute Engine path.

## Decision

Use Compute Engine for development. Define one reusable instance profile per
validated host family, with a pinned OS and driver, disk, private subnet,
workload identity, automatic deletion and explicit lifetime. An instance template
is an appropriate future implementation of that profile. Start from the
existing launch configuration and create a template only when it removes
repeated operational work. Keep workload configuration separate from the host
profile. The same image digest, immutable inputs and scientific CLI can run
from either mode. A development override is recorded as such and cannot
supply an experiment's frozen provenance.

Keep direct Compute Engine execution for the current workloads. Batch is the
first managed backend to qualify for future experiments. Add Workflows only
if it replaces operator availability as a dependency and the recovery
contract survives the change. SkyPilot is an alternative if we later need
provider portability or native GCP scheduling cannot serve the actual hardware.

## Development mode

Use private IAP TCP forwarding and enforced OS Login once an eligible Google
identity is verified. Constrain the port-22 firewall rule and target, use
short-lived SSH credentials and scope tunnel and OS Login permissions
separately. The previous external identity blocker remains relevant. The
organization administrator or an organization-eligible identity is necessary
if the external-user role is required. Project Owner permission for the
tunnel does not establish OS Login eligibility. Use the existing headless
route in the meantime. [OS Login setup](https://docs.cloud.google.com/compute/docs/oslogin/set-up-oslogin)
and [IAP TCP forwarding](https://docs.cloud.google.com/iap/docs/using-tcp-forwarding).

A developer can restart processes, inspect logs and test mounted fixes on one
VM up to its approved deadline. A writable cache holds regenerable dependencies,
and run-scoped outputs are copied off continuously. Keep external IP disabled,
use Private Google Access and the existing network and identity, and retain
only verified private artifacts under an expiry and cost ledger. No formal
statistical or experiment release gate is needed for routine debugging.
A sleeping process or disconnected SSH session does not stop VM billing.
Use provider DELETE and auto-delete disks independently of interactive access.

## Experiment mode

Use a versioned run manifest with Git revision, image digest, exact object
generations and hashes, host profile, cases, seeds, qualification and disposition
rules, resource ceilings and evidence contract. Stage verified inputs outside
research containers. Keep worker and verifier identities separate. Give images
and run inputs read scope, worker outputs create-only scope and independent
reviewer access only as authorized. Enforce scientific stops in the runnable.
Record each allocated attempt even when qualification or recovery fails.

| Capability | Verified support and boundary |
|---|---|
| Batch VM selection | Batch documents GPU machine selection, G4 fractional limitations and Compute Engine templates. Use only a single full G4 shape in an eligible region for the first candidate. Confirm actual template behavior, quota, version and zone availability in a bounded pilot. |
| Host graphics | Batch can install GPU drivers and pin a version where supported. Google calls out custom images and mixed script/container runnables without internet as cases requiring manual drivers. Prefer reusing a qualified COS/driver route where possible. Batch GPU scheduling does not establish CDI exposure, hardware Vulkan ray tracing, Isaac Sim 5.1 compatibility or private shader and asset resolution. Check actual device and driver, Vulkan ICD, Kit verdict, checkpoint and zero-command sensors before any task. |
| Private runtime | Batch supports blocking external access and private VPC subnets. Validate Private Google Access, Batch agent and API reachability, immutable registry pulls and worker exact-object IAM. Do not mount managed-network shares or use broad bucket access just for convenience. Use generation-pinned reads and checksum verification through the existing uploader/recovery contract. |
| Lifetime and retries | Batch exposes task maxRunDuration and maxRetryCount. Set retry count to zero for unique scientific cases. Task timeout does not guarantee artifact upload or bound queue time; alwaysRun cannot outlive the task timeout. Preserve periodic closed uploads, explicit job cancellation and post-terminal VM and disk checks. Demonstrate the actual provisioning-to-deletion bound before adopting. |
| Workflows | Google's example calls Batch jobs.create, polls jobs.get and deletes the job. Use a deterministic job ID with reconciliation on ambiguous create, bounded polling, an independent run deadline, and a failure path to cancellation and verified cleanup. Workflows persists without the Mac. It does not itself stream large bundles, run simulator checks or establish independence of the verifier. Validate a small receipt and delegate exact byte recovery to a separately scoped verifier before permitting release. Operator-side archival to Google Drive follows durable GCS recovery per [archival policy](gcp/ARCHIVAL_POLICY.md), without exposing personal Drive credentials to workers. |

Pin the host explicitly in the pilot. Batch defaults to its latest COS image
for container-only jobs and Debian when other runnable types are present.
Adding an uploader script can therefore change the default host OS. Size the
boot disk against the measured image, expanded inputs and peak evidence,
and test whether the pinned host and Batch agent coexist.
[Batch OS environments](https://docs.cloud.google.com/batch/docs/vm-os-environment-overview).

Primary sources read directly. [Batch GPUs](https://docs.cloud.google.com/batch/docs/create-run-job-gpus),
[VM templates](https://docs.cloud.google.com/batch/docs/create-run-job-vm-template),
[private Batch jobs](https://docs.cloud.google.com/batch/docs/job-without-external-access),
[Batch jobs API](https://docs.cloud.google.com/batch/docs/reference/rest/v1/projects.locations.jobs),
[Workflows Batch example](https://docs.cloud.google.com/workflows/docs/samples/workflows-connector-batch).

## Reuse and scope

| Existing component | Disposition |
|---|---|
| Per-platform Dockerfiles and pinned artifacts | Retain. Separate reusable runtime publication from per-attempt supervisor updates. Preserve approved GCS generations and registry digests through active development. |
| Cloud Build YAML and packaging | Simplify at the next necessary image change. Benchmark standard publication or digest-first BuildKit output before replacing export-and-recompress. Check immutable registry tag rules and deletion behavior. Keep the current Taco retry independent. |
| Private VPC, PGA, service identities, COS driver and CDI setup | Retain. Extract the proven host contract from each launcher before introducing shareable templates. Validate equivalent Batch graphics and isolation before replacement. |
| SmolWAM object_storage.py and recovery_gate.py | Retain as portable exact-object and independent receipt logic. Consider internal consolidation with current tests. Batch and Workflows supply orchestration, not content integrity. |
| session.py, platform workers, recorder, audit, restore | Retain scientific entry points and adapters. Simplify shared receipt packaging and safe extraction. Keep case selection, time alignment, original controller and evaluation inside platform code. |
| Taco launch.py and script-generated bootstrap | Retain as tested fallback. Replace only resource scheduling for workloads that pass Batch parity. Stop growing cross-zone search and capacity code while managed options remain viable. |
| supervise_gce.py, taco_operator.py and launchd helpers | Retain during transition. Replace Mac-dependent supervision with Workflows only after independent recovery, deadline, cancellation and cleanup pass. Keep operator-side final archival to Google Drive separate from release and worker credentials ([archival policy](gcp/ARCHIVAL_POLICY.md)). |
| One-off capacity scripts and obsolete SSH command sheets | Retire from active instructions after equivalent capability is validated. Preserve historical attempt evidence and repro commands with date and disposition. |
| BigQuery and billing reports | Retain post-run analysis and reconciliation. Keep warehouse out of runtime. Keep Cloud Logging for actual diagnostics and add Cloud Monitoring only when a specific signal or alert warrants it. |

The reusable layer should own only the manifest, preflight and scientific
release contract, exact-generation evidence and verifier, command and cost
limits, and portable results. Managed services own provisioning, identity,
scheduling and workload lifecycle where verified. Consider extraction after
two heterogeneous workloads share a stable contract and an actual gap remains.
Third-party artifacts, private configuration and archives stay outside any
future public package.

## Alternatives and agent tools

SkyPilot provides GCP cluster provisioning, Docker execution, internal IP and
proxy options, autostop and managed jobs with controller-backed recovery. It can
help with providers and GPU capacity search. Its controller, auth footprint,
private network reachability, G4 image and graphics support, manual retry
semantics and hard deletion behavior all need qualification. Disable automatic
scientific replay. Prefer Batch for this single-cloud programme and retain
SkyPilot as a bounded comparator when a concrete portability or capacity
requirement justifies it. [GCP permissions](https://docs.skypilot.ai/en/latest/cloud-setup/cloud-permissions/gcp.html),
[private and proxy configuration](https://docs.skypilot.ai/en/latest/reference/config.html),
[managed jobs](https://docs.skypilot.ai/en/latest/examples/managed-jobs.html).

Inspected [google/skills](https://github.com/google/skills/tree/1314e65b4119ad08930ea759af5df8dfb25b13b8)
and its [Codex adapter](https://github.com/google/skills/tree/1314e65b4119ad08930ea759af5df8dfb25b13b8/plugins/cloud/google-cloud-developer/.codex-plugin).
The plugin includes gcloud validation, authentication and onboarding recipes,
skill discovery and Developer Knowledge grounding. The current catalog has
direct Storage and Logging skills. GKE batch guidance is a different product.
No dedicated Cloud Batch or Workflows skill was found by name in the catalog.
Use primary service docs for those APIs. No plugin install or config change.
Developer Knowledge offers official docs retrieval. The plugin's Codex example
uses an API key and a dedicated API. Keep using official documentation directly
until an approved authentication mechanism materially improves the workflow.

| Remote MCP | Practical role and limit |
|---|---|
| Compute Engine | Read-only VM, disk, operations and machine facts first. Tool catalog includes mutating capabilities, so restrict identity grants and available tools. |
| Cloud Quotas | Read-only regional limits and ongoing request state. Quota never proves capacity. Avoid adjustment privileges for discovery. |
| Cloud Logging | Read-only queries for exact job/instance IDs and bounded time windows. Avoid broad access to private payloads. |
| Cloud Monitoring | Read-only metric descriptors, time series and diagnosis. Validate metrics independently of billing. Alert mutation outside this assessment. |
| Cloud Storage | Read-only object metadata and diagnosis. The 8 MiB server limit excludes large images and datasets. Keep exact-generation streaming and create-only API writes in deterministic code. |
| Developer Knowledge | Documentation only. Separate its credentials from the project operator and from artifacts. |

Production MCP connections were not exercised. Product APIs for Compute,
Quotas, Logging, Monitoring and Storage are enabled, but that does not prove
MCP permissions, endpoint reachability or tool behavior with Codex. Batch,
Workflows and Developer Knowledge APIs are not enabled in the inspected project.
Start with locally delegated read-only access where available, verify the tool
inventory, OAuth audience/scope, project and IAM permission, and enable only
when separately approved. No keys or broad roles. Agent tools do not replace
worker credentials. [Supported servers](https://docs.cloud.google.com/mcp/supported-products),
[authentication](https://docs.cloud.google.com/mcp/set-up-authentication-mcp-servers),
[Storage MCP limits](https://docs.cloud.google.com/storage/quotas).

Agents CLI 1.18.0 is installed. Its info command found no agent project here.
Its scaffold, local development and eval workflows can help a separately scoped
agent application. The current submission, qualification and recovery are
deterministic software tasks, so retain gcloud and current operators. No Agents
CLI deployment or inference is justified. The previous stateless reviewer
procedure remains archived.

## Minimal migration sequence

1. Complete Taco on the current stack. Record development and experiment profiles
   and immutable artifact inventories. Keep historical paths reproducible.
2. On the next approved debugging workload, qualify private access with an
   eligible identity and derive a versioned template from the existing Compute
   Engine profile. Verify read/write identity separation, log preservation,
   hash-checked outputs and provider deletion. If access remains blocked, use
   headless mode without weakening organization policy.
3. Separately approve one Batch qualification using a short synthetic CPU
   runnable to verify private networking, generation pinning, identity,
   evidence and cancellation. Then use one small non-stepping G4/Isaac smoke
   with the existing image and validated renderer. Cap at one VM, no automatic
   task retry, exact input, measured CUDA/Vulkan/Isaac/sensor checks and prompt
   teardown. Suggested reserve equals quoted CPU and G4 wall time, boot
   disk, retained storage and highest required recovery transfer. Reprice at
   approval. A 15-minute G4 window at the previously observed Iowa Spot rate
   is about US$0.45 compute before boot, storage, transfer, tax or FX.
4. Only after Batch parity, qualify a minimal Workflow with two states that
   simulate success and timeout, then connect a real Batch job. Ensure the
   submitter, verifier and worker are separately scoped and job cleanup is
   observable independently. Retire duplicated launcher paths only after
   the managed backend completes a real approved workload and archive recovery.

No new infrastructure, training or scientific changes follow from this assessment.
