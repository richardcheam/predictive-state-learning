# Research handoff · 24 December 2026

**Active branch:** `research/stage2-state-revision-spec` (branched from merged PR #21 `e920d45f5c2323a89a00b2493a9d527702987a16`; Draft PR #22 open as closed negative/`KILL` record).
**Operational state:** Stage 2 `QC-FSV` kill-test (`psl-qc-fsv-01`, `0.167 GPU-h` / `$0.1784` computed gross, strictly `us-central1-a`, `$0.00` egress) is **explicitly `KILLED`** (`EARLY_STOP_TIME_R_COLLAPSE` at `16/34` videos: `Time R` `-15.6 pp`, `60.0% -> 44.4%`; zero post-hoc tuning; `20/20` local tests passing; [spec & receipts](experiments/STAGE2_STATE_REVISION/spec.md)). Zero-GPU accounting on `qc_fsv_results.json` separates retraction (`57/64` false alarms removed vs. `7/64` true-GT hits) from kept-candidate re-grounding/ledger updates (`+6` `wrong -> right` fixes, `-3` regressions, net `tp_content 13 -> 15`; counting `2 -> 6` with `0` regressions). Mandatory baseline remains **`OneStreamer-4B + F1_cd6s`** (`15.6%` Joint F1, `34.1%` Time F1, `45.6%` ContAcc, `59.4%` Time R on `B1+B2`; `180s+` ContAcc `2/10 = 20.0%`); unconditioned JEPA surprise/shift, `F1`, `F2`, `F3`, text-only `QC-PSR` mocks, and `QC-FSV` are **FALSIFIED / CLOSED**. Zero active cloud compute (`0` GCE instances, `0` disks, `0` Batch jobs, ONLY `psl-p1-iowa` in `psl-p1-vpc`). Retention gates preserved: ContactWorld (**1 Jan 2027 06:00 UTC**), TaCo (**30 Dec 2026 11:51 UTC**), OmniPro AR images (**7 Jan 2027 00:00 UTC**). Closed workstreams untouched: `SPACE` (`$0.00`), PR #19 (`NIG-CWM`), PR #20 (`AP-WM`), PR #21 (merged), sealed splits (`E01`, `P2-A`, `AnyGoal`). No active cloud execution or spend authorized; local `rclone` `psl-gdrive:` OAuth token expired (`invalid_grant`) and requires operator refresh before Drive archival.

**Pre-Stage-2 Checklist (docs only — no GPU/code authorized):**
- (a) Offline/zero-GPU falsification pre-gate must pass before any Stage 2 run or spend.
- (b) Any Stage 2 candidate must report `Δ tp_content` (real numerator gain `> 2` at `180s+`, not denominator shrinkage) and paired video-bootstrap 95% CIs vs. `OneStreamer-4B + F1_cd6s` (`15.6%` Joint F1, `59.4%` Time R floor).
- (c) Compact edge/sim-to-real control notes (e.g., `INTACT-Zero`) and biology-JEPA transfer references remain parked outside PR #21.

**Infrastructure freeze & research transition.** Dedicated MLOps development is
closed; preserve all qualified infrastructure, `psl-workflows` IAM
([IAM.md](platforms/gcp/IAM.md)), pinned runtime images, staged inputs, and
Google Drive / LaCie archives. Cloud Workflows supervision
([workflows_batch_supervisor.yaml](platforms/gcp/workflows_batch_supervisor.yaml),
[Workflows record](platforms/gcp/WORKFLOWS_QUALIFICATION.md)) and Batch CPU
(`1216c`/`1216b`) are live-qualified; Batch G4 runtime compatibility is recorded
as **unverified due to capacity stockout (`ZONE_RESOURCE_POOL_EXHAUSTED`), not
software failure** ([GPU record](platforms/gcp/BATCH_GPU_QUALIFICATION.md)), and
must not be repeated solely for an infrastructure checklist. Headless Compute
Engine (`cos-125-19216-903-17`, `plan.py dev`) remains preserved as the
qualified GPU fallback; interactive OS Login (`104500187873672029196`) and
additional infrastructure integrations are deferred. Future authorized GPU
workloads perform required non-stepping qualification immediately before
scientific execution, reuse existing artifacts, and resolve routine capacity/engineering
issues autonomously within budget. Cumulative MLOps final-qualification spend
was ~US$0.03 est. gross of the US$2.00 cap (`$0.00` VM spend on G4 stockout);
`check_readiness.py --strict` confirmed `0` active cloud resources. ContactWorld
(`18 Dec 06:00 UTC`) and TaCo (`30 Dec 11:51 UTC`) retention extensions remain
pending Richard's explicit approval ([NEXT.md](NEXT.md)); stacked PRs #16, #17
and #18 are prepared for independent review in draft without merging.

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
