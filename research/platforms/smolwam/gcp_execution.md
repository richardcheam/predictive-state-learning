# P1 headless Compute Engine command sheet

**Provisioning requires separate owner approval.** Run one on-demand L4 on `g2-standard-4` in Iowa using the frozen research image. No external IP, Cloud NAT, or SSH prerequisite. Required OS Login stays enabled and serial access stays disabled. [Access decision](gcp_execution_access_2026-12-13.md) · [Frozen image build](gcp_build_recovery_2026-12-13.md)

## Selected host and verification

- **COS:** `projects/cos-cloud/global/images/cos-125-19216-903-17`, Linux amd64, Docker 27.5.1. Google's release metadata lists L4 driver **580.178.04** for this build. It satisfies CUDA 12.8 driver compatibility. The guest agent, Docker, credential helper and NVIDIA tooling belong to COS. The startup script installs the documented Google driver with `cos-extensions`, configures the NVIDIA runtime and CDI, and selects the GPU through CDI. Actual CUDA and EGL rendering require the approved live preflight.
- **Host supervisor:** Two pinned Google Artifact Registry images supply the AMD64 Cloud CLI plus bundled Python 3.14 and Docker client 20.10.24. Offline research containers use the same frozen digest and receive neither the Docker socket nor network. The trusted supervisor alone receives the Docker socket. Local validation ran the pinned SDK, Python, tar and checksum tools and verified the extracted client against a Docker 27.x daemon. The workload container passed its build-time imports and suite check. The [accepted P1 run](p1_result_2026-12-13.md) verified hardware EGL, live model loading and the 12-case path. The GPU startup selects the graphics configuration only after the hardware-rendering check passes.
- **Private dependencies:** The existing `psl-p1-iowa` subnet has verified Private Google Access and a default internet-gateway route. The pinned toolkit pulls through `gcr.io`, workload pulls use regional `pkg.dev`, and the official COS driver uses Google's installer registry and Storage release artifacts. Cloud Storage, Logging and the Compute metadata service provide the remaining runtime services. No third-party package downloads from the VM. The Ubuntu offline path would require staging and validating a kernel-matched driver, Docker/NVIDIA runtime and the SDK package closure. COS avoids those packages with signed release-matched drivers and supplies the Linux container runtime. [COS L4 and toolkit](https://docs.cloud.google.com/container-optimized-os/docs/how-to/run-gpus) · [Exact COS release](https://docs.cloud.google.com/container-optimized-os/docs/release-notes/m125#cos-125-19216-903-17) · [Private Google Access](https://docs.cloud.google.com/vpc/docs/configure-private-google-access) · [CUDA compatibility](https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html)

## Stage and freeze before launch

Prepare one unique run ID. Before creating the VM, archive the reviewed `session.py`, `recovery_gate.py`, `object_storage.py`, `driver.py`, `graphics.py` and `egl_probe.py` at the archive root in `supervisor.tar.gz`. Prepare a separate verified archive containing `model/`, `Wan2.1_VAE.pth`, `assets/`, `run.json` and a relative-path `SHA256SUMS`. Audit both archives for expected paths. The original source, exact dataset/mesh and model revisions and hashes remain in the [readiness report](../../assessments/smolwam_p0_readiness.md). Preserve these files locally on LaCie. Upload the reviewed archives create-only to the existing regional bucket under `inputs/`, recording the SHA-256 and exact object generation. No evaluation data or weights are baked into an image. No new build, large input upload or VM was performed during this preparation.

Confirm `g2-standard-4` capacity and quota for the selected zone, remaining total spend, and operator permissions for instance creation/deletion, logs and Storage. Reject existing VM/run IDs. Set `P1_RUN` (unique Compute Engine-compatible name), `P1_ZONE`, `P1_BUNDLE` and `P1_INPUTS` (generation-qualified `gs://…/inputs/…#GENERATION`), and the corresponding `P1_BUNDLE_SHA256` and `P1_INPUTS_SHA256`. Keep the Mac available to verify recovery and authorize episodes. The host can preserve evidence and reach its deadline independently if the operator disconnects.

## Launch once after separate approval

From repository root, use Bash. The 119-minute timestamp leaves 60 seconds inside the two-hour authorization ceiling, allowing for the documented up-to-30-second delay before Google begins termination. The supervisor reserves at least 15 minutes for preservation and the provider deadline is independent of host processes. [VM runtime limits](https://docs.cloud.google.com/compute/docs/instances/limit-vm-runtime)

```bash
set -euo pipefail
: "${P1_RUN:?}" "${P1_ZONE:?}" "${P1_BUNDLE:?}" "${P1_BUNDLE_SHA256:?}" "${P1_INPUTS:?}" "${P1_INPUTS_SHA256:?}"
P1_EPOCH=$(( $(date +%s) + 7140 ))
P1_DEADLINE=$(python3 -c 'from datetime import datetime, timezone; import sys; print(datetime.fromtimestamp(int(sys.argv[1]), timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))' "$P1_EPOCH")

bash research/platforms/smolwam/cos_startup.sh --validate-launch \
  "$P1_RUN" "$P1_EPOCH" "$P1_BUNDLE" "$P1_BUNDLE_SHA256" "$P1_INPUTS" "$P1_INPUTS_SHA256" gpu

gcloud compute instances create "$P1_RUN" --project=predictive-state-learning --zone="$P1_ZONE" \
  --machine-type=g2-standard-4 --provisioning-model=STANDARD \
  --image=cos-125-19216-903-17 --image-project=cos-cloud \
  --subnet=psl-p1-iowa --no-address --boot-disk-size=100GB --boot-disk-type=pd-balanced \
  --service-account=psl-worker@predictive-state-learning.iam.gserviceaccount.com --scopes=cloud-platform \
  --maintenance-policy=TERMINATE --no-restart-on-failure --termination-time="$P1_DEADLINE" \
  --instance-termination-action=DELETE --labels="psl-run=$P1_RUN" \
  --metadata="enable-oslogin=TRUE,block-project-ssh-keys=TRUE,serial-port-enable=FALSE,psl-mode=gpu,psl-run=$P1_RUN,psl-deadline=$P1_EPOCH,psl-bundle=$P1_BUNDLE,psl-bundle-sha256=$P1_BUNDLE_SHA256,psl-inputs=$P1_INPUTS,psl-inputs-sha256=$P1_INPUTS_SHA256" \
  --metadata-from-file=startup-script=research/platforms/smolwam/cos_startup.sh,psl-storage-client=research/platforms/smolwam/object_storage.py
```

Check live instance metadata before release. Require absolute DELETE, no restart, no deletion protection, auto-delete boot disk, expected service account, private subnet, no external addresses and required OS Login. Verify the Cloud Logging entry for this exact run and review the published preflight record. The separate operator principal downloads the exact preflight object generation, checks its size/hash and three PNG signatures, and publishes a create-only release containing the run, fresh nonce, preflight digest/generation and expiry. The worker cannot write the `inputs/gates/` prefix. A mismatched, expired or missing release stops the evaluation and leaves all cases unattempted. The gate does not carry commands.

```bash
gcloud compute instances describe "$P1_RUN" --project=predictive-state-learning --zone="$P1_ZONE" \
  --format='json(id,status,scheduling,terminationTimestamp,disks,deletionProtection,networkInterfaces,serviceAccounts,metadata.items.key)'
gcloud logging read "log_id(\"psl-p1\") AND textPayload:\"run=$P1_RUN\"" \
  --project=predictive-state-learning --limit=20
# After observing the expected VM metadata, run logs, and successful preflight publication:
python3 research/platforms/smolwam/recovery_gate.py \
  --target "gs://predictive-state-learning-p1-artifacts/runs/$P1_RUN" \
  --run-id "$P1_RUN" --verified-vm-and-logging
```

The existing supervisor runs the same 12 cases and uploads each episode and its receipt. A failure keeps partial and final records when time permits. Restore the final inventory and artifacts separately, verify hashes and videos, and record deviations. If evidence is durable and verified before the hard deadline, delete the VM under the approved scope. Independently confirm the VM and its recorded boot disk are gone, inventory other retained resources, and reconcile billed usage. No automatic retry.

## Gross cost envelope

Using the Iowa public rates and zero promotional offsets, reserve **US$3.09** including 25% contingency. Subtotal about **US$2.47** covers US$1.44 for two hours of G2 plus the 100 GiB disk (no external IP), US$0.115 computed for the three completed Cloud Build workers, US$0.434 for one month of the 4.34 GiB registry image, US$0.14 for 7 GiB of staging and outputs for one month, US$0.24 for 2 GiB egress, and US$0.10 for requests, logs, small offline BigQuery loading/queries and retention variance. Same-region artifact pulls and storage transfers are budgeted without public internet egress from the VM. Recheck the invoice, regional route and currency before launch. The cap remains US$5 equivalent including taxes and currency conversion. Budget alerts do not cap charges. [Compute](https://cloud.google.com/products/compute/pricing/accelerator-optimized) · [Disk](https://cloud.google.com/compute/disks-image-pricing) · [Registry](https://cloud.google.com/artifact-registry/pricing) · [Storage](https://cloud.google.com/storage/pricing)

## Worker Storage recovery gate

The corrected startup and supervisor use exact-object JSON API requests for uploads and generation-qualified reads. Bootstrap receives the approved small client via the `psl-storage-client` metadata file. Worker input retrieval, manifest and episode staging, receipts, final metadata, and both bootstrap log paths use that client. The operator release remains independently authored. Use a new execution ID and output/gate prefix; preserve the pinned input archive and its original run identifier as provenance.

Existing worker impersonation was denied. Both authorised CPU probes used a private Iowa `e2-micro` with Debian system Python, the existing worker identity and a 10 GiB auto-delete standard disk. The second probe validated the production exact-object client, independent generation-pinned restore and release, and worker publication of a terminal success record. Compute resources were removed. The isolated fixtures and evidence are recorded in the [decision log](../../decision_log.md). The probe estimate is below US$0.01 gross at zero promotional offset. [Compute pricing](https://cloud.google.com/compute/all-pricing) · [Disk pricing](https://cloud.google.com/compute/disks-image-pricing)
