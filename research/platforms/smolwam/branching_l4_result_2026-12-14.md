# Frozen branching feasibility result

**Execution accepted. The locked action-selection headroom criterion did not pass.** All eight predeclared starts were eligible and completed. Every branch reached official benchmark success within 128 post-anchor actions. The native-versus-attenuation comparison had zero native wins, zero attenuation wins and eight ties. The cadence comparison also had zero wins for either branch and eight ties. Both empirical oracles improved on the best fixed branch by 0 percentage points. Coverage was 4/4 per task, with zero discordances against the required three and zero oracle gain against the required 0.10. No starts failed, were interrupted, were ineligible or remained unattempted.

## Outcomes and timing

All entries in the final three columns are actions from anchor to benchmark success. The replan branch queried after eight actions in its first chunk, then returned to the native 16-action schedule.

| Task | Trial | Anchor | Native | 0.75 translation | Replan at eight |
| --- | ---: | ---: | ---: | ---: | ---: |
| 3 | 9 | 160 | 53 | 45 | 52 |
| 4 | 9 | 128 | 90 | 97 | 89 |
| 3 | 10 | 160 | 58 | 55 | 58 |
| 4 | 10 | 128 | 94 | 97 | 94 |
| 3 | 11 | 160 | 58 | 46 | 47 |
| 4 | 11 | 112 | 104 | 108 | 105 |
| 3 | 12 | 160 | 57 | 55 | 52 |
| 4 | 12 | 112 | 106 | 111 | 104 |

Attenuation reached success sooner on all four task-3 starts and later on all four task-4 starts. These are descriptive timing differences. They do not change the frozen binary outcome and cannot establish general preferences from four starts per task. The result rejects the locked headroom criterion for the specific candidate set and sample. The eight successful native outcomes leave no observed binary improvement margin in this screen. Other action candidates, settings with actual native failures, predictive ranking and predictive compression remain unevaluated.

| Phase | Reset s | Settling s | Prefix replay s | Simulator execution s | Inference s | Actual model calls | Cached anchor uses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Discovery | 98.60 | 56.06 | 0 | 28.82 | 10.63 | 70 | 0 |
| Native | 0 | 0 | 0 | 16.89 | 3.43 | 42 | 0 |
| Attenuation | 20.73 | 1.97 | 31.51 | 17.02 | 2.77 | 34 | 8 |
| Replan | 20.41 | 1.98 | 31.62 | 16.67 | 3.37 | 41 | 8 |
| Integrity | 1.89 | 0.23 | 4.25 | 0 | 0 | 0 | 0 |

Integrity suffix replay took 1.39 seconds and is separate from simulator execution above. The supervisor charged 5,698 actions against the 10,500 ceiling, including preflight allowances. The first eligible start passed exact contact replay. Independent comparison recomputed the frozen contrasts and verified the expected state hashes and journal counts. All eight forecast action arrays match their first 16 executed native commands exactly. Each corresponding endpoint is indexed at anchor plus 16, with both camera views and finite saved latents. The alternatives carry no forecast attribution.

## Execution, preservation and cost

Richard renewed one L4 allocation with a US$2.40 cumulative gross ceiling after accepting `b74a284632438548c08a37590a9c5fa2bf2d7a54`. A live capacity advisory reported obtainability 0.90 and estimated uptime of one hour for Belgium b. The two positive US recommendations estimated only 600 seconds. The one Belgium Spot request succeeded. The same pinned COS host, NVIDIA L4, research image digest, supervisor generation `1797209670135878` and input generation `1797123924460082` were used. The existing worker identity and security controls were retained in a temporary private subnet. The provider reported a DELETE deadline of 15:51:44.507291 UTC. Bootstrap, hardware EGL, CUDA/bf16, model loading and independent generation-pinned preflight recovery preceded release. The explicit NVIDIA EGL vendor JSON selected the hardware L4 renderer. The scientific supervisor exited zero at 15:26:23 UTC.

The live window from recorded start to verified deletion was 19 minutes 59.8 seconds. Compute is about US$0.155 using the US$0.4658/hour regional Spot estimate. Reserving US$0.445 for the 3.707 GiB inputs, US$0.347 for the 4.336 GiB image, and US$0.040 for disk, output transfer, recovery, storage, operations and contingency gives **about US$1.42 cumulative gross**, including prior US$0.08 and 35% tax/FX on this run at zero credit offset. Invoice reconciliation remains pending. The 45-minute, 1 GiB and US$2.40 ceilings were respected. Independent checks verified VM, boot disk and temporary subnet removal. [GCE capacity advisory](https://docs.cloud.google.com/compute/docs/instances/view-vm-availability) · [Belgium Spot rate](https://instances.usage.ai/gcp/compute/region/europe-west1) · [Artifact Registry transfer](https://cloud.google.com/artifact-registry/pricing) · [Cloud Storage pricing](https://cloud.google.com/storage/pricing)

The LaCie archive is `Research/predictive-state-learning/runs/psl-branch-l4-availability-20261214`, with the recovered records under `psl-branch-l4-202612141`. Twenty generation-pinned bundles totaling 9,751,188 bytes were independently restored with no errors. They include graphics, plan, preflight, eight start receipts and bundles, eight case receipts and bundles, and final metadata. Bootstrap and cloud logs, exact request and cleanup evidence, both audit outputs and archive hashes are preserved. No new video was required by the frozen screen. The earlier G4 failure remains a separate engineering result.

The authorized session is consumed. P2-A remains closed and P3 unselected. No further execution is authorized.
