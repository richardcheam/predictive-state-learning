# Batch CPU qualification checkpoint · 16 December 2026

**Blocked at worker IAM before submission.** Owner authorized the API and
a US$0.10 gross qualification. Batch API activation succeeded, operation
`operations/acat.p2-978415941548-31c1b636-38a0-4566-94ba-8d6ea8965c5c`.
Read-only Batch job listing succeeded and was empty. Existing Iowa subnet
`psl-p1-iowa` has Private Google Access. The requested identity is the
existing enabled `psl-worker@predictive-state-learning.iam.gserviceaccount.com`.
Operator has effective `iam.serviceAccounts.actAs` on that identity.
The project IAM permission probe was rate-limited then denied, so job
create/cancel/delete permissions were not verified directly by that probe.

Project IAM shows Logging Writer for the worker and no Batch grant.
Organization IAM returned no direct worker binding. The worker's exact-object
conditional bucket roles remain separate. Google requires `batch.states.report`
for the Batch agent. **The missing grant is project-scoped
`roles/batch.agentReporter` on this worker only.** Its predefined role has
just that permission. No grant was applied. A Batch service agent binding
was not visible immediately after activation. Recheck Google-managed provisioning
before submission. Avoid granting the Service Agent role to the worker or
operator. [Batch prerequisites](https://docs.cloud.google.com/batch/docs/get-started).

No fixture upload, job, VM or disk. Independent Batch, VM and disk inventories
were empty at close. No workload charge incurred. API enablement was the only
cloud mutation. No inference about runtime, observed cancellation latency,
storage writes, results or actual billing from this checkpoint.

## Budget and prepared cancellation

Iowa on-demand e2-standard-2 is US$0.06701142/h. With two serialized
15-minute admission-to-teardown windows compute is at most US$0.03351.
Reserve US$0.004 for boot disks, US$0.010 for tiny object, logging and
transfer operations and apply 1.35 for overhead, giving about US$0.065.
Reserve the balance to US$0.10 for bounded teardown. This depends on the
operator canceling by the clock and independently confirming deletion;
Batch task duration alone is not a wall-clock cap. Reprice before resuming.
[VM pricing](https://cloud.google.com/products/compute/pricing/general-purpose)
and [disk pricing](https://cloud.google.com/compute/disks-image-pricing).

The separate cancellation runnable publishes create-only started.json,
waits 210 seconds and fails if cancellation never arrives. The Batch task
limit is 300 seconds and maxRetryCount is 0. Wait for the marker before
native cancel so a queue-only cancellation cannot pass the test. Capture
terminal job and task evidence before deleting the job. No fixture execution
was performed. Five local tests passed. G4 qualification stays behind CPU
acceptance and separate approval.
