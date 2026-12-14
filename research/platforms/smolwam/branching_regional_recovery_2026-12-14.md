# Branching feasibility regional recovery — 2026-12-14

Richard authorized temporary regional subnets and regional launch changes for the unchanged experiment. The search used Northern Virginia, South Carolina and Oregon, with a six-request, 30-minute bound and at most one allocated GPU session. Local verification found eligible G2 zones, one free global GPU slot, one free on-demand L4 slot in each region and enough supporting CPU/disk quota. The reviewed VPC had a default route and the existing IAP rule remained scoped to its original target tag, which these requests did not use. Each candidate region received only a temporary /28 subnet in the existing VPC with Private Google Access. The launch requested no external IP, NAT, broader IAM or persistent service.

The exact archived supervisor generation `1797209670135878` was restored and byte-compared, including the frozen manifest. The same image digest, input archive generation `1797123924460082`, COS host image, startup code and worker identity were retained. No model or scientific code changed. Each request used a fresh provider DELETE deadline and boot-disk auto-delete. The earlier Iowa infrastructure was not a prerequisite for the new requests.

## Cost gate

The public regional on-demand G2 rates were US$0.704517824/hour in Northern Virginia and US$0.706832276/hour in South Carolina and Oregon. To fit the existing cap, request DELETE at minute 38, leaving one minute for provider termination latency and budgeting 39 billed minutes. The immutable supervisor's collection cutoff then falls at minute 29, preserving the 128-action scientific horizon and its time/recovery checks. The output cap remains 1 GiB.

| Reserved cost | USD before tax and currency margin |
| --- | ---: |
| 39 minutes at the highest shortlisted G2 rate | 0.45944 |
| 100 GB balanced boot disk | 0.015 |
| Iowa model/input transfer, 3,980,254,505 bytes at $0.02/GiB | 0.07414 |
| Iowa research image pull, 4,655,604,509 bytes at $0.01/GiB | 0.04336 |
| Cross-region VM upload and worker read-back, 1 GiB each | 0.040 |
| Operator recovery egress and three months of Iowa object storage, 1 GiB | 0.186 |
| Operations, logging and extra preflight read | 0.010 |
| Contingency | 0.015 |
| Prior attempt overhead | 0.001 |
| **Gross, including 35% tax/currency uplift and zero credit offset** | **1.13932** |

Public Google bootstrap image pulls incur no project-side ingress charge. The allowance accounts for the cross-region research registry pull. Subnets carry no separate projected per-hour charge. The transfer assumptions use dollars per GiB and reserve both directions for generation-pinned artifact preservation. Once verified, the US$0.02/GiB VM upload rate was reconciled by moving US$0.01 from contingency, preserving the same total. This is a conservative planning estimate, with actual costs below recorded separately. [G2 prices](https://cloud.google.com/products/compute/pricing/accelerator-optimized) · [Disk prices](https://cloud.google.com/compute/disks-image-pricing) · [Storage prices](https://cloud.google.com/storage/pricing) · [Registry prices](https://cloud.google.com/artifact-registry/pricing) · [VM-to-service transfer](https://cloud.google.com/vpc/network-pricing)

## Result and cleanup

**All six regional requests were rejected for L4 capacity** in 429.5 seconds. Each GCE insert finished with `ZONE_RESOURCE_POOL_EXHAUSTED_WITH_DETAILS` and reason `resource_availability`.

| Run suffix | Zone | Disposition |
| --- | --- | --- |
| x1 | us-east4-a | Stockout |
| x2 | us-east4-c | Stockout |
| x3 | us-east1-b | Stockout |
| x4 | us-east1-c | Stockout |
| x5 | us-west1-a | Stockout |
| x6 | us-west1-b | Stockout |

While x5's insert was pending, an instance record briefly showed `STAGING`. The insert then failed with the stockout code and no guest startup logs were present. Every rejected insert was followed by empty run-specific instance, disk, address and snapshot inventories before the next request. All three temporary private subnets were deleted. A separate final inventory confirmed that no resources from this search remained.

No GPU session ran, no scientific artifacts were generated, and all eight starts stay unattempted. Eligibility, oracle headroom, cadence effects, behavioural outcomes and live timings remain unmeasured. Estimated compute and disk cost is **US$0**, with **less than US$0.001 gross** cumulative estimated supervisor storage and verification reads, including earlier requests. Final billing is unreconciled. The 67 hash-verified records on LaCie under `runs/psl-branch-20261214-regional` include scoped launch requests, capacity errors, network provisioning and cleanup, the restored supervisor, cost records and the frozen disposition. The bounded attempt search is exhausted. Capacity was the blocker in the priced regions.
