# P2-A offline analysis · research lead only

The fixed sample contains 24 cases, all completed, with 19 benchmark successes and five step-limit failures. The paired anchor and P1 episodes are excluded. This report and its private diagnostics contain outcome information and must stay outside the prospective reviewers' context. The accepted [protocol](smolwam_p2a_protocol_proposal.md) governs labels and comparisons.

## Behaviour after the earlier instructed term

| Task | Earlier term | Successful cases: actions from earlier attainment to completion | Step-limit cases: actions after earlier attainment | Remaining term at step limit |
| --- | --- | ---: | ---: | --- |
| 3 | Bowl in lower drawer | 73–78 (6 cases) | 381 and 384 (2 cases) | Drawer closed |
| 4 | White mug on left plate | 111–124 (7 cases) | 428 (1 case) | Yellow-white mug on right plate |
| 8 | Second moka pot on cooking region | 192–203 (6 cases) | 328 and 343 (2 cases) | First moka pot on cooking region |

The drawer moved partway toward closure in both failed cases, ending at slide qpos −0.0537 and −0.0607 m against the strict closure threshold above zero. The bowl predicate stayed true. Both trajectories had three gripper-command sign changes after placement versus one in each successful drawer case. This is a command observation. Gripper aperture, contact and controller intent are unresolved.

In task 4's failed case, the later mug remained approximately 0.22 m horizontally from its target after the earlier placement. In task 8's two failures, the later pot remained about 0.44 and 0.48 m from the cooking-region reference at termination. In successful trajectories those offsets declined after the earlier term was attained. These offsets are descriptive geometry rather than substitute success predicates. The stove was already on after settling throughout the task-8 sample. Both task-8 failures concerned instructed placement.

The private LaCie directory `analysis/psl-p2a-20261213r2-owner` holds the verified 24-row summary, continuous diagnostic first/minimum/maximum/terminal values by predicate, action summaries, the post-attainment plot, scripts, checksums and candidate-window index. The original capture remains intact under `runs/psl-p2a-20261213r2`.

## Review windows and coverage

| Task | Candidate windows | Overlap groups for review | Odd queries | Full-horizon odd queries |
| --- | ---: | ---: | ---: | ---: |
| 3 | 1,813 | 16 | 76 | 73 |
| 4 | 1,509 | 16 | 68 | 65 |
| 8 | 2,795 | 16 | 107 | 104 |
| **Total** | **6,117** | **48** | **251** | **242** |

Enumerated the original 32-action persistence rule on all 24 traces. Successful episodes supplied 3,832 windows; failed episodes supplied 2,285. Consolidated windows that share actions and the same incomplete truth vector into review spans while retaining the original window coordinates. These 48 spans are review units. Confirmed event boundaries can split a span where observed progress resumes, and overlapping confirmed windows require deduplication at adjudication. The long unchanged intervals in successful cases demonstrate why persistence is an insufficient label. The nine odd queries with truncated horizons remain out of the primary scoring denominator. The 242 full-horizon queries are a maximum before applying target-family eligibility, indeterminacy and matched-score filters.

## Isolation and unresolved decisions

The analyst has seen terminal outcomes. No verified outcome-blind adjudicator pair or isolated prospective reviewer pair was available in this session. No prospective packets were distributed or scored. The locked independent procedure is pending. In particular:

- Stagnation, normal incomplete progress within candidate spans, spontaneous recovery and indeterminate observations require the two independent outcome-blind adjudicators. Mechanical grouping has not counted any of these spans as confirmed events. Unique confirmed-event counts and stagnation recurrence therefore remain undetermined. The two observed drawer step-limit failures alone are below the three-condition allocation rule; they cannot be pooled with the mug or pot failures or used to rule out recurrence on successful trajectories.
- The four-action predicate-loss rule produced **zero confirmed positive examples**. Detection sensitivity and warning lead time for that family are unestimable in this sample. Retain the eligible negative windows and compute false alarms if isolated scores become available. No false-alarm rate has yet been measured.
- Stagnation warning scores, false alarms, lead times, unsampled confirmed events and recovery times remain open. After adjudication use the event-specific shared eligibility mask and intersection of sealed query scores. Distinguish an event with no eligible sampled window from a scored event with a missed warning, and keep missing paired scores explicit. Keep stove events distinct from instructed placement events.

The next decision is whether to provide independent, access-isolated reviewers and adjudicators. Prospective reviewers must receive only sequential allowlisted packets, never this report, raw traces, review spans, terminal outcomes or conversation history. The comparison tests usable decoded forecast evidence under that review process. It leaves latent information content and recovery efficacy open. No P3 intervention has been selected.
