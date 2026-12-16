# GCP workflow for research experiments

Use this lifecycle for an approved workload whenever GCP is appropriate. Keep scientific code runnable from pinned inputs and configuration with portable outputs. GCP handles execution, storage and operations. The model, dataset, simulator, runtime, device, region, scientific tests and resource limits belong to the individual experiment. A previous run grants no new authority or budget.

## Define the run before choosing resources

Record these fields in the experiment protocol or versioned configuration. Link the run record to that version and record any approved deviations.

| Decision | Required evidence |
| --- | --- |
| Scientific contract | Objective, sampling and split, seed policy, independent unit, outcomes, baselines, controls, tolerances, exclusions and stopping rules |
| Runtime | Entry point, code revision, dependency lock, image digest if used, CPU architecture, memory, scratch space, accelerator count and precision where required |
| Data | Input revisions, content hashes, object generations where applicable, permitted locations and processing rights, expected output sizes and retention |
| Qualification | Workload-specific smoke check, numerical or behavioural reference, acceptable variation, recovery test and conditions for releasing the run |
| Authorization | Owner decision, allowed providers and adaptations, request and allocation counts, queue and billed-time limits, cumulative gross ceiling and prior spending |
| Recovery | Unique attempt ID, durable destination, checkpoint interval, allowable resume semantics, operator, termination mechanism and cleanup checks |

For example, CPU analysis can validate input schemas and known aggregates. Training may require a checkpoint restore including optimizer, scheduler, sampler and random state. A simulator can require renderer identity and reset-and-prefix replay. A deterministic within-device replay check and a cross-device comparison answer different questions. Specify each applicable test before observing outcomes. Record why a check is inapplicable. A failed comparison cannot be waived by changing tolerances after the fact.

## Execute and recover

1. **Reuse suitable components.** Check existing project, billing, quotas, IAM, network and storage. Prefer scoped workload identities, private access to required services and disposable compute. Use Cloud Build and Artifact Registry when an image is needed, reusing verified digests where compatible. A changed runtime needs its own validation. Keep credentials outside images, records and Git.
2. **Choose capacity by workload.** Compare eligible regions and machine types on compatibility, expected completion time, capacity evidence, data residency and total cost. Use CPU where sufficient. Consider on-demand, bounded Flex-start or interruptible Spot where supported. Spot requires an acceptable interruption and evidence-preservation plan. Verify current provider documentation, account quotas and prices. Availability scores and quotas cannot guarantee allocation.
3. **Enforce the cumulative envelope.** Add previous gross spend to the upper estimate for preparation, builds, queue-related resources, compute, disks, transfers in each direction, storage through retention, logging, analytics, approved retries, tax, currency margin and contingency. Budget at zero credit offset unless explicitly directed otherwise. Billing notifications are advisory. Bound requests, waiting, execution, output and recovery separately. Use provider-enforced termination with a latency reserve and independent cleanup verification. For queued jobs verify when billing and runtime actually start.
4. **Checkpoint before launch.** Record the run ID, approved configuration, pending operation, evidence destination and takeover steps in the handoff. Reconcile any earlier operation and check for live resources before creating another. On allocation verify the actual device, identity, network, disk lifecycle and provider deadline. Confirm the remaining window covers qualification, execution and preservation.
5. **Qualify and observe.** Verify immutable inputs and run the declared checks. For disposable workers, publish a small artifact to durable storage and independently restore and hash it before releasing consequential work. Bind release to the attempt and verified evidence. Use structured progress and failure logs, stall detection and periodic durable uploads. Keep raw records, manifests and checkpoints independent of optional analytics services.
6. **Handle failure explicitly.** Preserve completed, failed, interrupted and unattempted units. Distinguish a rejected allocation from a running workload. Reconcile ambiguous timeouts against provider state. Allow retries or checkpoint resumption only within the approved protocol and remaining cumulative limits. Prevent duplicate records and repeated scientific trials.
7. **Close the run.** Verify exact artifact versions and hashes, readability and applicable checkpoint restoration. Preserve irreplaceable results in a verified archive with a secondary copy; Google Drive (5 TB Google One) is the primary long-term archive destination per [archival policy](gcp/ARCHIVAL_POLICY.md), performed operator-side without exposing personal Drive credentials to workers, while keeping existing LaCie copies until verified migration and restore checks complete. Terminate disposable compute promptly after durable recovery, subject to the approved emergency deadline. Verify job, VM, disk, network and retained-resource inventories against the pre-run baseline. Record actual runtime, estimated gross cost and later billing reconciliation separately from immutable observations. Update the report and continuity records.

## Reuse boundaries

The [SmolWAM implementation](smolwam/README.md), [capacity history](smolwam/branching_capacity_strategy.md) and [L4 result](smolwam/branching_l4_result_2026-12-14.md) are worked examples. Their launchers embed project and workload assumptions. Inspect those assumptions before adapting any command. The L4, COS, EGL, Iowa storage, Belgium execution, exact replay checks and prior deadlines are specific to those runs.

Introduce managed orchestration, experiment tracking or warehouse analytics only for a demonstrated requirement. Preserve a portable execution and recovery path. No platform migration, service deployment or spending is authorized by this document.

## Autonomous operational recovery

Within owner-approved scope, diagnose routine faults and continue without repeated confirmation. Use one durable attempt ledger across sessions. Before submitting, reconcile pending operations, workloads, disks and prior cost. Reuse verified digests and object generations. Check regional compatibility, private connectivity, quota, full transfer costs and retention. Leave time and money for the complete run, independent restoration and cleanup. Recompute absolute provider deadlines for each launch.

Serialize requests. Retry automatically only after a confirmed pre-allocation capacity rejection, terminal provider operation and verified absence of residual billable resources. Back off with a bounded delay, vary eligible locations and reassess capacity evidence. Reconcile ambiguous results before proceeding. Stop searching on allocation. Never count a runtime failure as a stockout. Derive search limits from security, budget, resources, retention, execution and explicit owner constraints. Escalate material scientific changes, permission or security limits, and unavoidable cost or technical blockers. This grants no new scientific work.

### Reproducible fallback decisions

A GCP capacity or routine deployment failure is a routing decision within an authorized workload. Continue autonomously across compatible approved zones, regions and provisioning paths. Consider an equivalent authorized local path when it preserves the workload contract. Do not silently switch hardware, provider, data jurisdiction, identity or scientific tolerances. An unavailable zone alone is insufficient reason to suspend work. No paid fallback for a zero-cost CPU workload.

For future automation, use append-only attempt events in portable JSONL alongside the existing run record. Record UTC time, run and unique attempt IDs, parent attempt, protocol and input hashes, candidate route, compatibility and quota evidence, quoted maximum remaining cost including recovery, cumulative spend, deadline, redacted command or config digest, provider operation ID, disposition, evidence URI and cleanup verification. Include skipped options and reasons. Reconcile the last event against actual provider state before resuming. Record the chosen alternative and why scientific parity holds. Never serialize credentials. This is a logging contract, no new service required.

## Independent recovery and prompt teardown

Run the operator monitor as a service outside the interactive shell. On macOS use a
LaunchAgent with absolute ProgramArguments for Python, supervise_gce.py and its
private JSON config. Set explicit log paths and PATH for the recovery commands.
Keep the Mac awake, verify the job with launchctl print, and close the launching
terminal during a fixture dry run. The job must be live before the guest can
require operator release. A host logout or power loss can still interrupt the
monitor. Retain the independent provider DELETE deadline and disk auto-delete.

Configure the project, zone, instance, gcloud binary and ordered gates. Each
gate specifies a name, exact receipt URI, expiry epoch and recovery argv.
The recovery command must verify the exact artifact generation and hash,
validate the substantive verdict and only then publish an expiring release
when applicable. Configure terminal_receipt and recover_terminal to recover
a failed workload promptly. The final gate recovers evidence without publishing
a release. Bound each recovery call and use verified partial bundles if it fails.
The monitor requests deletion on completion, failure or expiry and checks
instance and disk inventory. If the API is unavailable, the provider deadline
remains the backstop. Independently verify resource cleanup afterwards.

For Taco include taco_preflight.py in the supervisor archive. Use a unique
TACO_RUN for each launch and operator command. Recover preflight and firm using
restore.py with --release and the pinned task configuration. Only release
preflight after the original provider lifecycle checks. Recover final and gentle
evidence before normal deletion. Exercise the service with synthetic receipts
and teardown before an authorized launch.

## Budgeted engineering campaigns

Record the gross allowance in its authorized currency, any funding condition,
and whether sequential replacements are approved. Price every admission using
zero credit offset, actual regional SKUs, VAT, FX, transfer, storage and
recovery. Reconcile incurred cost and reserve the maximum next workload and
retention cost before each commitment. Billing alerts are supplementary.
Provider deletion deadlines, serialized admission and an operator cost ledger
bound the spend. Do not equate an eligible billing account with credit coverage
for a specific SKU. When credit funding is required, use account-level scope
or prior SKU-level credits in Billing Reports or an existing billing export.

During active development retain the same private image by digest in Artifact Registry and staged inputs/outputs by exact generations in Google Cloud Storage when useful. Record who controls deletion, size, daily storage cost and a dated retention deadline. Reserve soft-deleted storage charges. Archive compact source and provenance evidence; move completed research artifacts, permitted datasets, checkpoints, runtime archives and videos to the private Google Drive archive per [archival policy](gcp/ARCHIVAL_POLICY.md), verify remote hashes and restore integrity before considering source deletion, and never expose personal Drive credentials to experiment workers. Delete VMs and boot disks as soon as evidence permits. Keep recovery, retries and final cleanup independently supervised. Verify the detached identity can write any required cloud recovery destination before launch. A one-shot operator must reject reentry for an already started attempt.

Separate zero-command qualification from the approved task runs. Preserve each
attempt's disposition and track commands and completed cases cumulatively.
Stop after the approved cases are captured. A routine runtime correction should
be mounted or configured against the existing verified runtime when feasible.
Rebuild only when the image is unavailable or the diagnosed change requires it.

## Development and experiment modes

Use the [implemented GCP quick start](gcp/QUICKSTART.md) for native development
plans, artifact resolution, the synthetic Batch fixture and optional agent setup.
Its status labels distinguish live-verified artifacts from unqualified adapters.

Share the runtime image, model and data manifests, application configuration
and scientific entry points. Keep private interactive debug resources separate
from frozen experiment runs. Development permits mounted fixes and restarts
within the budget and deadline. Experiments preserve frozen provenance,
qualification, independent release and auditable outcomes. Both modes use
private networking, bounded lifetime and verified durable evidence.

The [execution-mode assessment](gcp_execution_modes.md) records the source
audit, reuse decisions and migration gates. Qualify Batch before moving an
experiment, then Workflows if independent durable orchestration is needed.
Keep direct Compute Engine as fallback and SkyPilot as a comparator. Discover
official skills and assess read-only MCP scope before installing integrations.
