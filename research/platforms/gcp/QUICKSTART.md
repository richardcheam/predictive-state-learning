# GCP quick start

Run commands locally from `research/platforms/gcp`. Read [execution modes](../gcp_execution_modes.md).
The native profiles derive from previously qualified hosts. The development
wrapper and shared artifact resolver are locally tested. IAP development
and Batch remain unqualified. Existing experiment launchers are fallbacks.

## Development

Validate current region, quota, price, budget and private subnet before
provisioning. Resolve the live manifest without downloading payloads:

```sh
python3 plan.py artifact taco --check-remote
python3 plan.py dev taco-g4 us-central1-b psl-dev-taco 45
python3 plan.py dev smolwam-l4 us-central1-b psl-dev-smoke 45
```

The planner prints one native create command. It does not execute it. Use a
fresh instance name and generate the deadline immediately before the approved
request. Verify provider DELETE time, restart policy, auto-delete disk and
absence of external IP before connecting:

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
sudo tar -xf /tmp/editable.tar -C /var/lib/psl-dev/code
sudo /var/lib/nvidia/bin/nvidia-smi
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
sudo docker run --rm --network host -v /var/lib/psl-dev:/stage "$SDK" /usr/lib/google-cloud-sdk/platform/bundledpythonunix/bin/python3 /stage/object_storage.py get "$INPUT_URI" /stage/inputs.tar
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
The prior profile check found no usable POSIX account. A fresh
effective-policy query through the Org Policy API was unavailable because that
API is disabled. See the [verified historical diagnosis](../smolwam/gcp_execution_access_2026-12-13.md).

Minimum owner action is to identify an existing organization-eligible
managed account within the allowed principal set, if available. Verify IAP
TCP forwarding, OS Login profile/key and the already scoped IAP ingress using
that account. If it lacks permissions, approve only the necessary instance
or network-scoped grants. If there is no eligible identity, interactive
development stays blocked. Use the existing headless path. No new IAM binding,
organization policy exception or external address was applied.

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
