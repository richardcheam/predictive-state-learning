# GCP quick start

Run commands locally from `research/platforms/gcp`. Read [execution modes](../gcp_execution_modes.md).
Use `python3 check_readiness.py --strict` for a read-only check of clean GCP
inventories, private subnet access, worker identity, enabled/held APIs, live
TaCo artifact resolution and isolated `psl-gdrive:` state.
The native profiles derive from previously qualified hosts. The development
wrapper, shared artifact resolver and Batch CPU path are qualified. IAP
development, Batch G4 and Workflows remain unqualified. Existing experiment
launchers are fallbacks.

## Development

Validate current region, quota, price, budget and private subnet before
provisioning. Resolve the live manifest without downloading payloads:

```sh
python3 plan.py artifact taco --check-remote
python3 plan.py dev taco-g4 us-central1-b psl-dev-taco 45
python3 plan.py dev smolwam-l4 us-central1-b psl-dev-smoke 45
```

The planner prints one native create command. It does not execute it. Use
`python3 plan.py template taco-g4 psl-tmpl-taco-g4-v1` to render the reusable
Compute Engine instance template command from `hosts.json` + `dev_startup.sh`
without executing it. Use a fresh instance name and generate the deadline
immediately before the approved request. Verify provider DELETE time, restart
policy, auto-delete disk and absence of external IP before connecting:

```sh
gcloud compute instances describe psl-dev-taco --zone=us-central1-b --project=predictive-state-learning --format='json(scheduling,disks,networkInterfaces)'
gcloud compute ssh psl-dev-taco --zone=us-central1-b --project=predictive-state-learning --tunnel-through-iap
```

On the host, create a directory in persistent VM scratch, outside the COS
read-only root. Copy only reviewed source files into it. Example with a
local checkout packaged as `editable.tar`:

```sh
gcloud compute scp editable.tar psl-dev-taco:/tmp/editable.tar --zone=us-central1-b --project=predictive-state-learning --tunnel-through-iap
```

On the VM:

```sh
sudo test -f /var/lib/psl-dev/driver-ready
sudo mkdir -p /var/lib/psl-dev/{code,inputs,out}
sudo tar --no-same-owner -xf /tmp/editable.tar -C /var/lib/psl-dev/code
sudo chown -R "$(id -u):$(id -g)" /var/lib/psl-dev/code
sudo env LD_LIBRARY_PATH=/var/lib/nvidia/lib64 /var/lib/nvidia/bin/nvidia-smi
```

Use the selected artifact record for `IMAGE`, `INPUT_URI` and `INPUT_SHA256`.
Stage the exact input through the existing trusted SDK and Storage helper,
never by giving the research container access to the metadata identity.
For TaCo the archive is an uncompressed tar. The source of
`object_storage.py` is `../smolwam/object_storage.py`. Copy it to
`/var/lib/psl-dev/object_storage.py` through IAP before running this host
command:

```sh
SDK=gcr.io/google.com/cloudsdktool/google-cloud-cli@sha256:558671688c91ef65a29b78feccc09f33096aa976ff7b47d61c863e355469a583
sudo docker run --rm --network host -e SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt -v /var/lib/psl-dev:/stage "$SDK" /usr/lib/google-cloud-sdk/platform/bundledpythonunix/bin/python3 /stage/object_storage.py get "$INPUT_URI" /stage/inputs.tar
printf '%s  %s\n' "$INPUT_SHA256" /var/lib/psl-dev/inputs.tar | sudo sha256sum --check
sudo tar --no-same-owner -xf /var/lib/psl-dev/inputs.tar -C /var/lib/psl-dev/inputs
sudo docker pull "$IMAGE"
sudo docker run --name psl-debug --runtime=nvidia --network=none --hostname=localhost --cap-drop=ALL --security-opt=no-new-privileges -e NVIDIA_VISIBLE_DEVICES=nvidia.com/gpu=all -v /var/lib/nvidia/bin:/opt/nvidia-bin:ro -v /var/lib/nvidia/lib64:/opt/driver:ro -v /var/lib/psl-dev/code:/code -v /var/lib/psl-dev/inputs:/inputs:ro -v /var/lib/psl-dev/out:/out -it "$IMAGE" bash
```

The development shell does not start a scientific entry point. Edit mounted
source and restart a process in the shell or use `sudo docker start -ai
psl-debug` after exit. For graphics preflight consult the platform guest script.
Before deleting, recover the required outputs to persistent storage or the
operator archive and verify hashes. Stage via the trusted exact-object helper
or copy out through IAP. Verify both inventories after deletion:

```sh
gcloud compute instances delete psl-dev-taco --zone=us-central1-b --project=predictive-state-learning
gcloud compute instances list --project=predictive-state-learning --filter='name=psl-dev-taco'
gcloud compute disks list --project=predictive-state-learning --filter='name=psl-dev-taco'
```

## OS Login blocker

Prior verified policy restricts IAM to the organization principal set.
The active consumer Gmail identity is external to OS Login even with
project and organization administrative roles. The organization-scoped
`roles/compute.osLoginExternalUser` grant to this identity was rejected by
domain-restricted sharing. IAP forwarding permission already exists.
The live profile query returned zero POSIX accounts and zero SSH keys. A fresh
effective-policy query through the Org Policy API was unavailable because that
API is disabled. See the [verified historical diagnosis](../smolwam/gcp_execution_access_2026-12-13.md).

Minimum owner action is to identify an existing managed Cloud Identity
or Google Workspace user **belonging to this project's parent organization
and allowed by its IAM principal restriction**, if one exists. A Gmail
account with administrative roles, or a managed user in an unrelated
organization, is still external for OS Login. Verify the eligible user's
OS Login profile, instance access and IAP permission with that identity.
No eligible directory user was verified in the standalone organization.
If none exists, continue headless. Supporting an external human would require
an independently authorized organization-level path for the External User role,
consistent with the effective principal restrictions. No policy change is proposed.


## Build and artifact reuse

Treat `artifacts.json` as a dated reference. Use the resolver before building
or transferring bytes. It checks expiry, pin format, live registry and object
generation/size. Verify the SHA after transfer. A missing catalog entry is
insufficient reason to rebuild. Consult the corresponding platform record
for other archived inputs and check its retention first.

For a **future approved** publication, validate the Docker buildx runner and
private auth, then use BuildKit's direct digest export. This avoids
docker-save and recompression. Example from a native amd64 build host:

```sh
docker buildx build --platform linux/amd64 --metadata-file build-metadata.json --output "type=image,name=$IMAGE_REPO,push-by-digest=true,name-canonical=true,push=true" .
```

Set `IMAGE_REPO` to an approved private package without tag or digest.
Recheck the emitted digest in Artifact Registry. Optional registry cache
flags are `--cache-from type=registry,ref=$CACHE_REF` and
`--cache-to type=registry,ref=$CACHE_REF,mode=max`. Use a separately approved
mutable cache ref with lifecycle and dedicated permissions. Never write a
mutable cache to the shared immutable repository. This publication path is
prepared and untested. The existing TaCo image and storage are unchanged.

## Batch CPU qualification

Render the runnable and fixture locally. The job uses one task and one
private CPU VM, no automatic retry, a five-minute task timeout, a fixed
container digest and an exact-object read/write contract. The task only
reads a short synthetic string, records its hash, and creates a result and
receipt. It never imports scientific code or stages TaCo assets.

```sh
WORK=$(mktemp -d)
RUN=psl-batch-probe-001
python3 batch_fixture.py input "$WORK/fixture.txt"
python3 batch_fixture.py job "$RUN" 123 > "$WORK/example.json"
python3 -m pytest -q test_workflow.py
```

**After separate live approval**, use a fresh run ID. Stage the fixture and
replace the example generation with the actual one:

```sh
URI="gs://predictive-state-learning-p1-artifacts/inputs/$RUN/fixture.txt"
gcloud storage cp --if-generation-match=0 "$WORK/fixture.txt" "$URI"
GEN=$(gcloud storage objects describe "$URI" --format='value(generation)')
python3 batch_fixture.py job "$RUN" "$GEN" > "$WORK/job.json"
gcloud batch jobs submit "$RUN" --location=us-central1 --project=predictive-state-learning --config="$WORK/job.json"
gcloud batch jobs describe "$RUN" --location=us-central1 --project=predictive-state-learning --format='json(status)'
python3 batch_fixture.py verify "$RUN"
gcloud batch jobs delete "$RUN" --location=us-central1 --project=predictive-state-learning
```

Start an independent operator clock before submission. Cancel by deleting the
job at the 15-minute admission-to-teardown limit, including if queued. Verify
the terminal job and actual VM/disk inventory using the Batch job UID/labels
or operation record. Keep the operator available through cleanup. Task
maxRunDuration bounds the task, with queue time and provisioning separate.
Retry neither tasks nor submit automatically. On successful independent
verification archive the run receipt and remove only the fixture generations
with approval. For a live cancellation test use a separate unique synthetic
job and the same small budget. No persistent controller is required.

The Batch CPU qualification passed and closed across private networking,
`roles/batch.agentReporter`, `SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt`
for bundled Python HTTPS calls, exact-generation receipt/result verification and
active-task cancellation (`1216a`/`1216c`/`1216b`). See the
[qualification record](BATCH_QUALIFICATION.md). Measured cancellation latency on
`1216b` was ~165 s from `CANCELLATION_IN_PROGRESS` to `CANCELLED` (~287 s from
admission to terminal), so reserve at least ~3 minutes for teardown in any
future Workflows or operator supervision and keep independent VM/disk checks.

For the approved cancellation test, render a distinct job and wait for its
create-only started marker. Then use native cancellation and preserve job/task
status before deletion:

```sh
CANCEL_RUN=psl-batch-probe-cancel-001
python3 batch_fixture.py job "$CANCEL_RUN" 1 --cancel-fixture > "$WORK/cancel.json"
gcloud batch jobs submit "$CANCEL_RUN" --location=us-central1 --project=predictive-state-learning --config="$WORK/cancel.json"
gcloud storage objects describe "gs://predictive-state-learning-p1-artifacts/runs/$CANCEL_RUN/started.json" --format='value(generation)'
gcloud batch jobs cancel "$CANCEL_RUN" --location=us-central1 --project=predictive-state-learning
gcloud batch jobs describe "$CANCEL_RUN" --location=us-central1 --project=predictive-state-learning --format=json > "$WORK/cancel-status.json"
```

The marker command must succeed while the task is running. Generation 1 is
unused by the cancellation-only runnable. If pending, poll within the same
15-minute budget. Cancel at the budget deadline even if never started and
record that as an incomplete cancellation test. Wait for terminal state
before final export, then delete and independently check VM and disk inventory.

### G4 qualification hold

Use `hosts.json` and the live TaCo artifact record to draft the single full
G4 host selection after CPU acceptance. Reuse pinned driver, exact input
and the existing TaCo zero-command preflight. `batch_g4.py` renders the
non-stepping G4 Batch preflight spec (`--template` optional, `maxRetryCount: 0`,
`TACO_NONSTEPPING=1`, pinned digest and exact input generation) and never
submits; `ledger.py` validates append-only JSONL attempt logs; and
`workflows_batch_supervisor.yaml` is a **draft / un-deployed** Cloud Workflows
supervision template reserving 240 s for Batch teardown (`workflows.googleapis.com`
remains disabled). Verify Batch OS agent compatibility, private driver access,
NVIDIA device injection and hardware Vulkan before policy and sensor checks.
Batch's container runtime and manual GPU driver path need live validation. Do
not copy the CPU job and change only the machine type. Keep scientific commands
disabled. Require separate G4 authorization and a quoted deadline, verified
teardown and artifact budget after CPU qualification. The existing GCE fallback
remains available under separate authorization.

## Official agent tools

Discover applicable Google skills at [google/skills](https://github.com/google/skills).
The verified Google Cloud Developer bundle contains gcloud syntax validation,
auth/onboarding guidance and official documentation discovery. Use published
skill instructions across compatible agents, or consult the same primary docs
directly. The installed Agents CLI is for agent application projects and is
unnecessary for deterministic fixture execution.

The disabled `mcp.readonly.example.toml` shows remote endpoints for Codex.
For other agents use the same HTTPS URLs with the client's authenticated MCP
configuration. Capability is bounded by the identity's IAM grants and exposed
tools. Restrict to instance/operation inspection, quotas, log queries,
monitoring reads and object metadata. If the client cannot reliably limit tools,
keep the entry disabled or use gcloud with a separately scoped read identity.
Developer Knowledge at `https://developerknowledge.googleapis.com/mcp` is a
documentation service with separate auth. No credentials were created,
installed or exported. Use short-lived OAuth and avoid saved service account
keys. Do not paste credentials into messages or run manifests. Bulk exact
transfers, submissions and verification stay in deterministic code. See
[Google Cloud MCP authentication](https://docs.cloud.google.com/mcp/authenticate-mcp)
and [server catalog](https://docs.cloud.google.com/mcp/supported-products).

## Long-term archival

Keep Google Cloud Storage for active workload inputs, outputs and independent
recovery, and Artifact Registry for reusable runnable images. Google Drive
(Google AI Pro, 5 TB Google One) is the primary long-term archive destination
for completed artifacts, permitted datasets, checkpoints, runtime archives,
videos and evidence, using `archive.py` (one-way resumable `rclone` transfers
with `--immutable --checksum`, frozen manifests and independent restore checks)
from an operator host (never exposing personal Drive credentials to experiment
workers). Keep existing LaCie archives intact until migration and independent
restore verification complete. See [ARCHIVAL_POLICY.md](ARCHIVAL_POLICY.md).
