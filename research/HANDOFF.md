# Research handoff · 17 December 2026

**GCP workflow checkpoint.** The [quick start](platforms/gcp/QUICKSTART.md)
covers agent-independent development (`plan.py`), exact-generation artifact and
bundle verification (`inputs.tar#1797421845041317`, `bundle04.tar.gz#1797429822679277`),
cost estimation (`plan.py cost`), least-privilege IAM ([IAM.md](platforms/gcp/IAM.md)),
Batch GPU preflight specs (`batch_g4.py`, [GPU record](platforms/gcp/BATCH_GPU_QUALIFICATION.md)),
live-qualified Cloud Workflows supervision (`workflows_batch_supervisor.yaml`,
[Workflows record](platforms/gcp/WORKFLOWS_QUALIFICATION.md)), readiness checks
(`check_readiness.py --strict`), and Drive archival (`archive.py`).
Key-free `psl-workflows` IAM (`roles/batch.jobsEditor`, `roles/logging.logWriter`,
`psl-worker`-only `roles/iam.serviceAccountUser`, conditional `runs/*/receipt.json`
`roles/storage.objectViewer`) and live Workflows supervision passed end-to-end
across policy rejections, async disconnect recovery, `409` config-hash mismatch/match
reconciliation, negative `403` `result.json` IAM, interruption takeover (`128.20 s`),
`execution_deadline_exceeded` (`166.20 s`), and `queue_deadline_exceeded` (`37.27 s`).
The gated bounded `taco-g4` Batch preflight (`psl-batch-g4-qual-01`, `5bbd6abc-...`)
hit `ZONE_RESOURCE_POOL_EXHAUSTED` (`g4-standard-48` Spot stockout in
`us-central1-{b,c,f}`) and auto-cancelled cleanly at `300 s` (`$0.00` GPU/VM
spend, `0` leaked resources); cumulative assignment spend ~US$0.03 est. gross
of US$2.00 cap. Batch CPU (`1216c`/`1216b`) and Drive archival (`13,302`
files + `41`-file qualification archive, verified SHA-256, LaCie untouched) are
closed. OS Login remains deferred for consumer Gmail (`104500187873672029196`);
qualified headless GCE launchers remain available under their approval gates.
ContactWorld (`18 Dec 06:00 UTC`) and TaCo (`30 Dec 11:51 UTC`) retention
extension recommendations are recorded in [NEXT.md](NEXT.md).

Read [AGENTS.md](../AGENTS.md), [NEXT.md](NEXT.md) and [strategy.md](strategy.md)
first. Richard owns science, spending, execution and merges. Coding agents
implement approved work and exercise independent judgement. Independent
scientific review precedes material decisions. The repository and private
archives are the durable context. No active research execution or new
expenditure is authorized. P3 remains unselected.

## Repository

| Draft | Branch | Base | Verified review boundary |
|---|---|---|---|
| [#16](https://github.com/richardcheam/predictive-state-learning/pull/16) | research/cumulative-strategy | main | 1178ed24d533f75fd4d92fdb2c9ffa03b896a706 |
| [#17](https://github.com/richardcheam/predictive-state-learning/pull/17) | research/physical-knowledge-assessment | #16 branch | 08d5e06c578098cc8d3bb1e7954d89a7eff9467a |
| [#18](https://github.com/richardcheam/predictive-state-learning/pull/18) | research/contactworld-system-readiness | #17 branch | Use synchronized branch tip. Latest work requires independent review. |

Main is f359e23297e26c79bf12a385d5a552e3c286d281, verified squash merge of
#15. All three PRs are open drafts. The active local worktree is
`/tmp/psl-compression-assessment` on Richard's Mac. Another agent may use a
regular clone. Fetch, compare local and upstream heads and check the GitHub
stack before writing. The ZIP records its exact source commit.

## Current evidence and next decisions

- [TaCo result](platforms/taco/result.md) and [artifact inventory](platforms/taco/evidence_inventory.md)
  cover the two completed Vitasoy rollouts, 285 commands, private recordings
  and offline recomputation. Neither rerun nor new scientific evaluation is required.
- [ContactWorld](platforms/contactworld/deployment.md) has a working predictive
  planner and 12 completed rollouts. The original sustained-insertion gate
  failed. [S2](platforms/contactworld/s2.md) and [Q1](platforms/contactworld/q1_result.md)
  preserve the diagnostic review and negative ranking feasibility result.
  The ContactWorld registry exception requires an owner decision by **18 December
  06:00 UTC**. See [cleanup procedure](platforms/contactworld/registry_cleanup.md).
- [AnyGoal development](experiments/anygoal_dev/README.md) closed after negative
  aggregate feasibility. Pair 5 is descriptive. Keep the 24 evaluation pairs
  sealed. [Route B](assessments/route_b_qualification.md) was an unexecuted
  analytical no-go. Route C is inactive.
- [SmolWAM P1](platforms/smolwam/p1_result_2026-12-13.md) closed with 11/12.
  [P2-A](assessments/smolwam_p2a_closeout_recommendation.md) captured 24 cases
  and left recurrence, warning usefulness and intervention efficacy unmeasured.
  Keep the reviewer package sealed. [Branching screen](assessments/smolwam_branching_closeout_2026-12-14.md)
  failed its headroom criterion. All candidates achieved 8/8. Predictive ranking
  and compression remain untested. Earlier investigations remain closed.
- The [GCP workflow](platforms/gcp_workflow.md) and [execution-mode audit](platforms/gcp_execution_modes.md)
  describe the development and experiment split, reusable tools and qualification
  gates. No Batch, Workflows or SkyPilot migration approved.
- No active VM observed at handoff. TaCo live retained image and data expire
  **30 December 11:51 UTC** at latest. Verify current state before any
  generation-specific cleanup. Billing and credits remain separate from results.

Google Drive (Google AI Pro, 5 TB Google One; `psl-gdrive:predictive-state-learning/`)
is the verified primary long-term research archive per
[archival policy](platforms/gcp/ARCHIVAL_POLICY.md) (`13,302` files, `43.766 GiB`,
SHA-256 audited and restore-checked). Historical copies on the private LaCie
volume remain untouched until explicit owner cleanup approval. Never expose
personal Drive credentials (`rclone.conf`) to experiment workers or Git; retain
GCS for active workload inputs/outputs/recovery and Artifact Registry for
reusable images. Do not fetch scientific payloads into a fresh environment when
the existing archive is accessible. Use the [decision log](decision_log.md) for
historical authorization, not to revive spent allocations or canceled protocols.
Refresh the [component registry](component_registry.md) before the next major
scientific decision.

## Merge sequence

1. Keep #16, #17 and #18 draft. Independent review does not authorize ready status or merge. #16 targets main. The last checked main is `f359e23297e26c79bf12a385d5a552e3c286d281`. #17 targets #16’s branch so only the assessment diff is shown. Record the #16 base pin above even if the branch is deleted.
2. On Richard’s explicit #16 approval, fetch, check GitHub head equals the exact approved SHA, current main is its ancestor, and checks and conflicts allow merging. Stop on divergence. Squash only #16 with a head guard. Fetch the resulting main, record the merge SHA and verify its tree equals #16’s approved tree.
3. Preserve the reviewed #17 tip and tree. Inspect GitHub’s actual base after #16. A squash can leave the old ancestry in the PR diff. Reconcile only the commits after `1178ed24d533f75fd4d92fdb2c9ffa03b896a706` on the verified main if needed, preserving original commits and avoiding a shared branch rewrite without approval. Target main, verify the resulting tree against the preserved #17 tip and check the GitHub diff contains only assessment and continuity changes. Stop on unexpected differences.
4. Obtain independent verification and Richard’s separate approval of the final #17 head. Repeat head, ancestry, squash and tree checks. Neither documentation merge permits execution.
5. For #18 preserve the updated reviewed tip and tree before changing its base. The original boundary is #17 at `08d5e06c578098cc8d3bb1e7954d89a7eff9467a` (tree `6a806fcf4a5bf20287a0431ad408e4b962be9898`). The independent review covered #18 at `ad0327ebe6d312a1390f515fa872dee1c7aaea45`, before implementation and deployment. The final child requires fresh review. Require the #17 squash tree to equal that boundary tree. With authorization reconcile ancestry by incorporating verified main into the child without rewriting history. Require identical child tree and identical binary diff from original parent to child versus main to reconciled child. Check GitHub base and file list. Repeat independent review, separate exact-head approval, guarded squash and main tree verification for #18. No merge grants deployment permission.
