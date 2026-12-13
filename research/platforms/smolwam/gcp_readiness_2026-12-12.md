# GCP infrastructure readiness · 2026-12-12

**Blocked before staging and build.** Richard reported upgrading the existing billing account and accepted preparation at PR #13 `a507e76`. Account-specific Welcome credit amount, scope and expiration after upgrade were unavailable through the authenticated project billing interface. Verify in the existing account's **Billing → Credits** using status, balance, scope and end date before submitting a build. No new project or billing account was created.

Enabled and verified Compute Engine, Cloud Quotas, Cloud Build and Artifact Registry in `predictive-state-learning`. Enabled Cloud Billing Budget API for the separately authorized alerts. Created and independently read back a project-only €4 monthly alerts budget excluding all credits with current spend thresholds of 50%, 80% and 100%, using default billing IAM email recipients. This is a conservative notification threshold, separate from the US$5-equivalent total authorization envelope.

| Quota | Scope | Limit / usage | P1 needs |
| --- | --- | ---: | ---: |
| GPUs (all regions), `GPUS_ALL_REGIONS` | Project | 0 / 0 | 1 |
| NVIDIA L4, region quota `NVIDIA_L4_GPUS` | `us-central1` | 1 / 0 | 1 |
| CPUs all regions | Project | 12 / 0 | 4 |
| CPUs | `us-central1` | 200 / 0 | 4 |
| SSD-backed Persistent Disk allowance | `us-central1` | 250 GiB / 0 | 100 GiB |
| Regional in-use addresses | `us-central1` | 8 / 0 | Up to 1 |
| Regional instances | `us-central1` | 24 / 0 | 1 |

**Exact increase pending approval:** Compute Engine API → **GPUs (all regions)** → project `predictive-state-learning` → set limit **0 → 1**. Regional L4 needs no increase on current readings. Verified G2 machine offering in Iowa zones a/b/c through the project CLI. Stock remains unknown. [Allocation quotas](https://docs.cloud.google.com/compute/resource-usage)

The existing Iowa default subnet is `10.128.0.0/20` with Private Google Access off, an internet gateway route, and project-level OS Login enabled. Firewall rules allow public SSH and RDP. This configuration is unsuitable for the proposed public-IP VM as-is. Before P1 approve a restricted access path preserving OS Login. One option is a dedicated subnet/network with a tagged IAP-only ingress rule for TCP 22, scoped IAP IAM and an ephemeral IP for outbound access. Price any alternative NAT design first. Verify firewall and IAP selection before provisioning. No network or SSH settings changed. [IAP TCP forwarding](https://docs.cloud.google.com/iap/docs/using-tcp-forwarding)

Foundation Builder left four active labelled projects. Development (`cs-project-gzzykkic`), nonprod (`cs-project-qxo7uzqo`) and central logging (`cs-project-shz1yddm`) are billing-enabled. Prod (`cs-project-vtznnbt6`) is unlinked or billing disabled. Development and nonprod have default VPCs. Listing found no buckets in the four projects, and no VM, disk or registry in the two with Compute and Artifact Registry APIs enabled. This was a targeted inventory and does not establish zero spend or a full list of organization changes. No Foundation Builder resource was changed.

Established `/Volumes/LaCie/Research/predictive-state-learning/` on 4 TB exFAT LaCie with 3.9 TB free. A small write/read/hash probe passed. Created archive subdirectories and saved filtered quota and budget evidence in `analysis/2026-12-12-gcp-readiness/`. The permanent archive still needs a second independent copy for unique results.

The [Iowa rate-based estimate](gcp_execution.md#all-in-planning-estimate) remains **US$3.13 pre-credit**, including contingency, using public list rates checked again during this stage. No billable build, bucket, registry, build or runner identity, or VM was created after the stop gate. Actual image size, digest, imports, and build logs are pending. Once global quota, the grant, and restricted SSH are resolved, resume the one-build preparation sequence. P1 provisioning requires a separate decision.

## Follow-up after the approved quota increase

Authenticated `gcloud` reads confirmed global GPU limit **1**, usage **0**, and `us-central1` L4 limit **1**, usage **0**. Filtered evidence is in the LaCie readiness archive as `quota-after-approved-increase.json`. Both quota requirements are satisfied. Public pricing still supports the $3.13 pre-credit estimate. The linked billing account remains active, but the post-upgrade promotional grant's current status, balance, scope and end date remain unverified. The owner was asked for the Billing → Credits fields. The explicit credit stop gate applies before infrastructure creation and build. The restricted IAP/OS Login commands are prepared; no new network, VM, build, storage or identities were created during this check.

## Replacement grant and exact billing link

Authenticated project billing and account listing matched the same open billing account ID, ending `23A111`, displayed as **My Billing Account**. **My Billing Account 1** has a different ID. Richard supplied direct Credits console evidence for the replacement Welcome credit: Available, €273.17 of €273.17 remaining, one-time, net pricing, December 12, 2026 through March 13, 2027, scope “Certain usage; see the terms for free trial.” The original grant shows expired on December 12, 2026. A sanitized record is archived on LaCie.

Google's terms distinguish access after upgrade from credit scope. The account can use GPUs, but the replacement grant's application to the exact Iowa on-demand G2/L4 bundle remains unconfirmed. The build uses native x86 Cloud Build, private registry/storage and logging. Cloud Build's e2-standard-2 public free allowance is separate from the grant. Budget the build at its full list rate ($0.18 at 30 minutes), with registry and other charges already included in the $3.13 pre-credit envelope. The build does not use a G2 SKU or managed generative AI API. Since the explicit stop applies when eligibility is unclear, obtain written billing confirmation for the disputed SKU or explicit authorization to proceed with the relevant stage on a zero-credit assumption. No build was submitted during this verification. [Google Cloud Free Program](https://docs.cloud.google.com/free/docs/free-cloud-features) · [Free Trial terms](https://cloud.google.com/terms/free-trial) · [Cloud Build pricing](https://cloud.google.com/build/pricing)
