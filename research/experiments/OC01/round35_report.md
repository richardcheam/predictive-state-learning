# OC01 Round 35 — corrected accounting, supervised cloud dry run, revised costs

## 1. Corrected resource accounting

Nine phases of 6,000 steps for each of 3 seeds: **162,000 training steps** (Round 34's 54,000 was wrong: it omitted the seeds). By stage: **G0** (Aonly, Bonly, two blind controls): 72,000. **G1** (FT from the existing Aonly checkpoints): 18,000. **Subsequent comparisons** (FZ, RP, Joint = 2 phases): 72,000. No threshold or hyperparameter was changed. The episode-bootstrap intervals are conditional on the three trained seeds (clarification added to the locked protocol); per-seed results are preserved.

## 2. Dry run (authorised: at most $0.25, 10 minutes of GPU training, one RTX A6000 with six vCPUs)

| Item | Result |
|---|---|
| Instance | prototyping mode, RTX A6000 48 GB, 6 vCPUs, 47 GB RAM, 100 GB disk, template `base` (Ubuntu 22.04, torch 2.12.1+cu130, numpy 2.5.0, CUDA available); created 10:55:31 CET, RUNNING after about 21 s |
| Identification | no instance existed before; one appeared (id 0, uuid a5koiqsf); unambiguous |
| Upload | script plus the A training data, 145 MB, about 20 s; no credentials were sent (the SSH key printed by `tnr create` is that instance's own key) |
| Training, stage 1 | 60 s cap: 1,838 steps; **30.6 steps/s including warm-up, 35.1 steps/s steady state** (after the first 50 steps) |
| Peak VRAM | **1.47 GB** (allocated); 1.4 GB used and 29% GPU utilisation seen by `nvidia-smi` during stage 2, so the run is limited by the Python and data side rather than the GPU |
| Data handling | batch assembly 4.2 s of 60 s (7%); data load to GPU 8.5 s for 145 MB |
| Checkpoint recovery | stage 1 saved on the time stop; stage 2 printed "resumed at 1838" and continued to step 2,000 |
| Stage 2 | **I stopped it after about 60 s of its 540 s allowance** because the measurement and the recovery test were complete; its own timing record was not written. The "112 it/s" in its log is a display bug (it divided resumed steps by session time); fixed in the script, and the saved JSON reports steps completed in the session |
| Deletion | `tnr delete 0` at 10:59:07 CET; four consecutive `tnr status` calls then returned an empty list |
| Billable time | 10:55:31 to 10:59:07, **3 min 36 s** |
| Expenditure | **about $0.02** at $0.35 per hour (computed, not read from billing), against the $0.25 cap |
| Credit | **not verified**: the CLI cannot show it. Please read your balance in the console; it should be about $6.32 if the $6.34 you reported was current. The docs do not say what happens at zero credit |
| Pricing | A6000 $0.35 per hour with 6 vCPUs and 100 GB disk included; per-minute billing; no egress fee; the page carries two conflicting date stamps (Dec 10 and Sep 30) and the instance cost estimate printed by the CLI was "$0.00/hr", so the all-in rate is unconfirmed by billing |

**Corrections found while running (all applied to `cloud_dryrun_plan.sh`):** the real flags are `--mode prototyping` and `--disk-size-gb` (my `--disk` was wrong); `timeout` does not exist on macOS (used Python for local time limits); `tnr connect` accepts commands on stdin. Only a local supervisor, which was me, guaranteed deletion. **There is no guaranteed spending cap**: terminating training does not stop billing, instances have no auto-shutdown, and a local watchdog dies if the laptop sleeps. This session was supervised in real time with deletion verified; future sessions must be as well, and if I cannot supervise one, it should not be started. Remaining risk: an instance left running costs $0.35 per hour (about $8.4 per day, more than the credit).

## 3. Revised costs (measured rate 33 to 35 steps/s; evaluation time is an estimate)

Rate used: 33 steps per second (between the 30.6 session rate and the 35.1 steady rate). Per 6,000-step phase: about 3 minutes.

| Stage | Steps | Training time | Evaluation (estimate) | Setup (measured about 5 min) | Billable total | Cost at $0.35 per hour |
|---|---|---|---|---|---|---|
| G0 | 72,000 | 36 min | 12 checkpoints, 1 to 2 min each | 5 min | about 65 to 75 min | about $0.38 to $0.44 |
| G1 (FT; same session if possible) | 18,000 | 9 min | 3 checkpoints | 0 to 5 min | about 15 to 25 min | about $0.09 to $0.15 |
| FZ, RP, Joint | 72,000 | 36 min | 9 checkpoints | 5 min | about 55 to 65 min | about $0.32 to $0.38 |
| **All three** | **162,000** | **82 min** | 24 checkpoints | 5 to 15 min | **about 2.0 h** | **about $0.70** |

Locally on the M1 the same work takes about 18.4 hours of training at 2.44 steps/s (G0 8.2 h, FT 2.0 h, rest 8.2 h) plus evaluation, so the cloud is about 13 times faster and costs under $1 for the whole of Stage 1. Per-session checkpoint recovery works, so an interrupted session can resume. Evaluation time on the GPU was not measured (the evaluation set includes C and branches) and is the main uncertainty; a G0 session that overran to 2 hours would still cost under $0.70. Concurrent runs on the six vCPUs could shorten wall time but were not tested.

## 4. Status and next approval

Stage 1 execution is **not started**. Awaiting your review of these results and approval for the G0 session (about $0.45 including margin), run supervised. If you prefer, G0 and FT can share one session to avoid a second setup, but FT runs only if G0 passes, so I would pause between them in the same session or accept a second 5-minute setup.
