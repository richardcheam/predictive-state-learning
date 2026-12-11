# OC01 Round 34 — Stage 1 baselines: protocol lock, implementation, cloud preparation

Status: protocol locked, baseline code written and smoke-tested on a data subset (30 steps per condition, discarded), cloud dry run **prepared but not run** (needs owner approval of at most $0.25). No scientific training has been run. No instance exists, nothing was purchased.

## 1. What was locked

[stage1_protocol_locked.md](stage1_protocol_locked.md) (commit `d3b4e6d`, before any scientific training): conditions (Aonly, Bonly, Aonly_blind, Bonly_blind, FT, FZ, RP, Joint; 3 seeds; 6,000 steps per phase; 54,000 steps in total), the motion mask, stationary-frame control, aggregation and normalisation, causal open-loop rollout, evaluation-only probes, and criteria G0 (at least 20% over copy-last on A and B separately at horizon 3; at least 10% over the matched action-blind model in contact windows; within-group hand-displacement correlation of at least 0.5 on matched-start branches; object responses descriptive because the drawer branch effect is weak) and G1 (fine-tuning raises A error after B by at least 25%, interval lower bound above 10%, every seed above 10%; no artificial forgetting). G2 to G4 stay provisional. C test data were inspected in the Round 33 audit, so the study is not blind or confirmatory; the few-shot primary condition is 20 episodes (10 expert plus 10 noisy; the 100-episode condition is dropped); routing is defined as causal (past observed transitions only, fixed over the open-loop horizon) but not implemented.

## 2. Implementation and checks

`oc01_baselines.py`: resumable training (checkpoints every 500 steps, `--max-seconds` stop), shared Aonly checkpoint, blind, frozen-encoder and replay variants, evaluation with per-episode sums, regime labels, probes, matched-start branches, and a report step with bootstrap intervals. Two mistakes in the Round 33 timing script were corrected in this version: the proprio fed back during open-loop prediction now comes from the model's own head (the earlier script fed ground truth proprio, a leak), and proprio constants are fixed in advance rather than taken from data. Smoke test: all six training variants, three evaluations (including probes and C windows), and the report step ran end to end; branch evaluation ran on A and B (40 groups each, 7 alternatives, 50% contact; true hand-displacement spread 0.02 to 0.03 m across alternatives). The branch data were regenerated with two context frames before each branch point so that the alternative actions start at the last context frame; C branches were still regenerating when this report was written.

## 3. Thunder Compute: what could be verified (official docs and read-only checks)

- **MCP visibility.** The Thunder MCP server is not configured in this session. The documented install is `claude mcp add --transport http thunder-compute https://www.thundercompute.com/mcp` followed by `/mcp` authentication in the browser; this changes your Claude configuration, so I have not run it. It is not required: `tnr` 2.0.51 works for `status` and shows no instances. `tnr <command> --help` crashes with a stack overflow in the help wrapper (affects `create`, all help); the commands themselves are documented.
- **Create:** `tnr create --gpu a6000 --num-gpus 1 --vcpus 8 --template base --disk 100`; a non-interactive flag is not documented (the global `-y` exists), so prompts may need to be answered by hand. Availability and live prices are not in the CLI docs; the MCP has `get_availability` and `get_pricing`. Verified price from the pricing page checked 2026-12-11: RTX A6000 48 GB $0.35 per hour, 6 vCPUs and the first 100 GB of disk included; extra vCPUs $0.04 each per hour. Availability could not be verified without creating an instance.
- **Terminate:** `tnr delete <id>` (confirmation; `-y` skips). "Billing stops immediately when an instance is deleted." Deletion removes all data.
- **No native stop.** To pause, snapshot, delete, restore. Snapshots cost $0.05 per GB per month. Compute is billed per minute while running only. **No auto-shutdown, idle timeout or maximum runtime exists for instances**, so termination must be external: `cloud_dryrun_plan.sh` starts a local watchdog that deletes the instance 30 minutes after creation (worst case about $0.18) and caps training with `--max-seconds 600` and `timeout`. A local watchdog does not protect against the laptop sleeping (the Mac slept for hours in Round 33); the only guard against that is the instance's own `timeout` and that I delete the instance at the end of the same session, which I will verify with `tnr status`.
- **Data and recovery:** `tnr scp <src> <id>:<dst>` (recursive; rsync). Upload is about 0.7 GB. Checkpoints are written every 500 steps and runs resume; results are downloaded before deletion.
- **Credit.** The CLI does not show account credit. I cannot verify the $6.34 balance or the remaining credit after the dry run without the console or MCP billing tools; I will ask you to read the balance before and after.
- **Reliability judgment.** Cloud access is usable but not fully verified: instance creation flags and availability are untested, there is no native auto-stop, credit cannot be read from the CLI, and a payment method must exist on the account (I did not check it). A bounded local run is the fallback (section 4).

## 4. Cost of the scientific baselines

Measured on the M1 (Round 33 timing and Round 34 smoke test): 2.44 steps per second on MPS. Training is 54,000 steps. Evaluation of one checkpoint (A, B, C test, probes, branches) took on the order of minutes on MPS (not measured on an idle machine).

| Where | Training | Evaluation (24 checkpoints) | Total | Money |
|---|---|---|---|---|
| Local M1 (measured rate) | about 6.1 h | about 2 h (estimate) | about 8 h | $0 |
| A6000 at 10 steps per second (assumed) | 1.5 h | 0.4 h | about 2.2 h with setup | about $0.77 |
| A6000 at 20 steps per second (assumed) | 0.75 h | 0.4 h | about 1.5 h | about $0.51 |
| A6000 at 40 steps per second (assumed) | 0.4 h | 0.4 h | about 1.1 h | about $0.39 |

The cloud rows assume setup of 0.3 h and a rate not yet measured on a GPU; they are estimates, not measurements. The dry run itself: about 17 minutes in total (creation, upload, 10 minutes of training, download) at $0.35 per hour is about $0.10, with a hard cap near $0.18 from the watchdog, inside the proposed $0.25. The full baselines are expected to cost under $1 in the cloud, within the $5 target and the $6.34 credit, if the measured rate is at least 10 steps per second.

## 5. Approvals needed

1. Approve the dry run: at most $0.25, one RTX A6000 instance, 10 minutes of training, deleted at the end. Please confirm the account has a payment method and read the credit balance before and after (the CLI cannot).
2. Approve the Stage 1 baseline execution afterwards (local or cloud, as the measured rate suggests), separately.
