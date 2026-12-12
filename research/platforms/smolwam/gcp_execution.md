# P1 GCP command sheet · pending approval

The authenticated project is active and linked to an open billing account with project billing enabled. This flag also applies to a linked trial account. The linked grant's expiry, eligible SKUs and account upgrade state are unavailable from the project billing API. Confirm them in the linked account's **Billing → Overview → Free credit** and **Billing → Credits**. Richard previously reported Free Trial, €273.17 and 90 days remaining. If exact SKU eligibility is absent from the grant view, confirm it with Cloud Billing Support. GCE and Cloud Quotas APIs are disabled, so project quota could not be read. Cloud Build and Artifact Registry are also absent from the enabled services list. The public catalog lists G2 in Iowa zones a/b/c. Live placement remains subject to quota and availability. [Free Program](https://docs.cloud.google.com/free/docs/free-cloud-features) · [GPU locations](https://docs.cloud.google.com/compute/docs/regions-zones/gpu-regions-zones)

Run only the blocks Richard approves. Select the existing billing account and approve an upgrade separately in Billing → Overview if still Free Trial. Keep all resources in Iowa for this estimate. In particular, keep the only billable build native x86 in Cloud Build.

## Enable and check capacity

```bash
export P1_PROJECT=predictive-state-learning P1_REGION=us-central1 P1_ZONE=us-central1-a
gcloud services enable compute.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com \
  --project="$P1_PROJECT"
gcloud compute project-info describe --project="$P1_PROJECT" --format='json(quotas)'
gcloud compute regions describe "$P1_REGION" --project="$P1_PROJECT" --format='json(quotas)'
gcloud compute machine-types list --project="$P1_PROJECT" \
  --filter='name=g2-standard-4 AND zone~us-central1' --format='table(name,zone)'
```

Check one global GPU, one regional L4 GPU allowance and disk, IP and vCPU capacity. Approval for a quota increase is conditional on a shortfall. No reservation or automatic fallback.

## Create the minimal services and run one build

```bash
export P1_REPO=psl-smolwam
export P1_BUCKET="gs://${P1_PROJECT}-p1-artifacts"
export P1_BUILD_SA="psl-build@${P1_PROJECT}.iam.gserviceaccount.com"
export P1_VM_SA="psl-worker@${P1_PROJECT}.iam.gserviceaccount.com"
export P1_IMAGE="${P1_REGION}-docker.pkg.dev/${P1_PROJECT}/${P1_REPO}/smolwam:$(git rev-parse --short HEAD)"
gcloud artifacts repositories create "$P1_REPO" --repository-format=docker --location="$P1_REGION" --project="$P1_PROJECT"
gcloud storage buckets create "$P1_BUCKET" --location="$P1_REGION" --uniform-bucket-level-access \
  --public-access-prevention --project="$P1_PROJECT"
gcloud iam service-accounts create psl-build --project="$P1_PROJECT"
gcloud iam service-accounts create psl-worker --project="$P1_PROJECT"
gcloud artifacts repositories add-iam-policy-binding "$P1_REPO" --location="$P1_REGION" --project="$P1_PROJECT" \
  --member="serviceAccount:$P1_BUILD_SA" --role=roles/artifactregistry.writer
gcloud artifacts repositories add-iam-policy-binding "$P1_REPO" --location="$P1_REGION" --project="$P1_PROJECT" \
  --member="serviceAccount:$P1_VM_SA" --role=roles/artifactregistry.reader
for identity in "$P1_BUILD_SA" "$P1_VM_SA"; do
  gcloud projects add-iam-policy-binding "$P1_PROJECT" --member="serviceAccount:$identity" --role=roles/logging.logWriter
done
gcloud storage buckets add-iam-policy-binding "$P1_BUCKET" --member="serviceAccount:$P1_BUILD_SA" --role=roles/storage.objectViewer
gcloud storage buckets add-iam-policy-binding "$P1_BUCKET" --member="serviceAccount:$P1_VM_SA" --role=roles/storage.objectCreator
gcloud storage buckets add-iam-policy-binding "$P1_BUCKET" --member="serviceAccount:$P1_VM_SA" --role=roles/storage.objectViewer
git archive --format=tar.gz --output=/private/tmp/psl-p1-source.tar.gz HEAD:research/platforms/smolwam
gcloud storage cp --if-generation-match=0 /private/tmp/psl-p1-source.tar.gz "$P1_BUCKET/build/$(git rev-parse HEAD).tar.gz"
gcloud builds submit "$P1_BUCKET/build/$(git rev-parse HEAD).tar.gz" --project="$P1_PROJECT" --region="$P1_REGION" \
  --config=research/platforms/smolwam/cloudbuild.yaml \
  --service-account="projects/$P1_PROJECT/serviceAccounts/$P1_BUILD_SA" --substitutions="_IMAGE=$P1_IMAGE"
gcloud artifacts docker images describe "$P1_IMAGE" --project="$P1_PROJECT" --format='value(image_summary.digest)'
```

The submitter needs actAs on the two service accounts and rights to the selected services. Keep the bucket dedicated to P1. Validate build results and run the dependency checks in Cloud Build against the resulting image before provisioning. Record the digest and use the fully qualified repository plus `@sha256:…`. Build failure stops the sequence. No rebuild or chargeable retries without authorization.

## Prepare restricted SSH

After credit confirmation, use a dedicated custom network with no inherited public SSH or RDP rules. Use an ephemeral external IPv4 for outbound downloads while restricting inbound SSH to IAP. This keeps the original IP cost allowance and avoids a new NAT dependency. Grant the named operator IAP tunnel access restricted to port 22 and OS Login access appropriate to the bootstrap tasks. Keep OS Login and exclude project SSH keys on the VM. [IAP TCP forwarding](https://docs.cloud.google.com/iap/docs/using-tcp-forwarding) · [OS Login](https://docs.cloud.google.com/compute/docs/oslogin/set-up-oslogin)

```bash
export P1_NETWORK=psl-p1-vpc P1_SUBNET=psl-p1-iowa
gcloud services enable iap.googleapis.com --project="$P1_PROJECT"
gcloud compute networks create "$P1_NETWORK" --subnet-mode=custom --project="$P1_PROJECT"
gcloud compute networks subnets create "$P1_SUBNET" --network="$P1_NETWORK" \
  --region="$P1_REGION" --range=10.60.0.0/28 --project="$P1_PROJECT"
gcloud compute firewall-rules create psl-p1-iap-ssh --network="$P1_NETWORK" \
  --allow=tcp:22 --source-ranges=35.235.240.0/20 --target-tags=psl-iap-ssh --project="$P1_PROJECT"
gcloud compute firewall-rules list --project="$P1_PROJECT" \
  --filter="network~/$P1_NETWORK$" --format='table(name,direction,sourceRanges,allowed,targetTags,disabled)'
```

Record IAM and rule metadata before any VM starts. For the later VM, test with `gcloud compute ssh "$P1_RUN" --tunnel-through-iap --zone="$P1_ZONE" --project="$P1_PROJECT"`. Confirm the actual instance uses the dedicated subnet and IAP tag. Do not change the default network's rules.

## Provision and verify before rollout

Choose and record an exact public Linux image URI (not a mutable family) that provides a compatible NVIDIA driver, Docker GPU runtime, gcloud, and the logging path; verify its pricing. Set `P1_BASE_IMAGE` to that exact URI, `P1_RUN` to a unique run ID, `P1_DEADLINE` to an approved UTC RFC3339 timestamp within two hours of creation, and `P1_DIGEST_IMAGE` to the verified registry reference. Use the approved subnet for remote access (for example via IAP, with no inbound internet SSH rule). Inputs are staged only after approval and verified from the pinned manifest on the VM.

```bash
gcloud compute instances create "$P1_RUN" --project="$P1_PROJECT" --zone="$P1_ZONE" \
  --machine-type=g2-standard-4 --provisioning-model=STANDARD --image="$P1_BASE_IMAGE" \
  --subnet="$P1_SUBNET" --tags=psl-iap-ssh --metadata=enable-oslogin=TRUE,block-project-ssh-keys=TRUE \
  --boot-disk-size=100GB --boot-disk-type=pd-balanced --service-account="$P1_VM_SA" \
  --scopes=cloud-platform --maintenance-policy=TERMINATE --no-restart-on-failure \
  --termination-time="$P1_DEADLINE" --instance-termination-action=DELETE \
  --labels="psl-run=$P1_RUN"
gcloud compute instances describe "$P1_RUN" --project="$P1_PROJECT" --zone="$P1_ZONE" \
  --format='json(id,scheduling,disks,deletionProtection,networkInterfaces)'
```

Compare the returned timestamp, DELETE, no restart, no deletion protection and boot-disk auto-delete before using the VM. On the host, authenticate Docker to the registry and pull by digest. Verify `nvidia-smi`, `docker image inspect`, `python -m pip check`, library imports, approved input SHA-256 files, directory roots, and CUDA/EGL through the preflight. Use the VM identity to upload a small known file with `gcloud storage cp --if-generation-match=0`. Use the separate operator identity to download the generation-qualified URI and compare SHA-256 before launching the supervisor. Send a labelled host log with `gcloud logging write psl-p1 "preflight run=$P1_RUN" --project="$P1_PROJECT"` and verify it independently with `gcloud logging read`. Redirect the supervisor stdout/stderr to its run log and preserve it with the outputs. Run the exact supervisor command in the [handoff](README.md) with the matching Unix deadline.

After storage restore and manual video checks, the separately authorized operator runs `gcloud compute instances delete "$P1_RUN" --project="$P1_PROJECT" --zone="$P1_ZONE"` if the deadline has not already deleted it. Verify the recorded VM and boot-disk IDs individually with `gcloud compute instances describe` and `gcloud compute disks describe` in the same project/zone. A confirmed resource-not-found result is expected. Check project inventories for trailing disks, snapshots and reserved addresses. Preserve the final inventory and any partial-run status. Only the approved bucket/image retention remains billable.

## All-in planning estimate

Iowa list rates, before promotional offsets, exchange rates and taxes. Budget $1.45 for two hours of G2 plus 100 GiB balanced disk and ephemeral IPv4, $0.18 for a single 30-minute native x86 build, $0.40 for up to 4 GiB registry retention for one month, $0.13 for up to 6.5 GiB Standard staging/storage for one month, $0.24 for up to 2 GiB egress, and $0.10 combined for operations, logs, small post-P1 BigQuery loads/queries and retention variance. Subtotal $2.50 and total **about US$3.13 with 25% contingency**. Proposed total authorization stays US$5-equivalent including any taxes and currency conversion. Reprice the selected region, network and host image before submission. No second VM or build is assumed. The Compute Engine deadline bounds VM lifetime. Budget alerts do not bound total charges. [Compute](https://cloud.google.com/products/compute/pricing/accelerator-optimized) · [Cloud Build](https://cloud.google.com/build/pricing) · [Registry](https://cloud.google.com/artifact-registry/pricing) · [Storage](https://cloud.google.com/storage/pricing) · [BigQuery](https://cloud.google.com/bigquery/pricing)
