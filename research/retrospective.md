# Programme retrospective (Round 49, 2026-12-12)

**Status: active experimentation paused** (owner decision, Round 49). The broader scientific ambition remains active; no successor experiment is defined or queued. This document summarises and points to the authoritative reports; it does not replace them. Details, numbers and caveats are in the linked files and the [decision log](decision_log.md).

## 1. Original scientific objectives
- **Charter question** ([charter](charter.md), [proposal](proposal.md)): can a compact learned predictive state preserve evidence from experience needed to evaluate alternative future interactions under partial observability and changing downstream objectives?
- **Long-term trajectory:** a cumulative path from predictive representation learning to persistent predictive states, multimodal learning, latent reasoning and continuous autonomous intelligence. Peer-reviewed publication is an explicit long-term objective (Round 11).
- **Round 43 reset** ([strategy](strategy.md)): keep the aim, but start from an established world model that demonstrably plans. Any contribution must improve a behavioural capability, with representation analysis explaining it.

## 2. Completed investigations and findings
| Investigation (rounds) | Question | Main finding | Report |
|---|---|---|---|
| **E01** (9–27) | Does a compact predictive state lose decision-relevant information that a full-history reference keeps? | Instrument validated (M1: eight gates passed, gate 7 inconclusive). Exact analyses showed prediction-optimal compact codes can carry zero decision value. Neural attempts failed; **H1 not tested**. Terminated for insufficient expected novelty and feasibility. | [E01 final report](experiments/E01/final_report.md) |
| **WM01 / WM01-A** (28–31) | Can a frozen LeWM's own signals choose informative interactions (hidden damping in PushT)? | Prospective model signal below simple baselines (selection 0.29 against 0.38; contact ranking 0.24 against 0.53 for action magnitude). Memory-transfer and continual-compositional directions assessed and not funded. | [WM01-A report](experiments/WM01/wm01a_report.md), [feasibility](experiments/WM01/feasibility_report.md), [memory transfer](experiments/WM01/memory_transfer_assessment.md), [continual compositional](experiments/WM01/continual_compositional_assessment.md) |
| **OC01** (32–40) | Offline continual predictive learning; physical composition on the drawerpnp curriculum. | Predictive learning beats copy-last; sequential training causes **selective** forgetting (+55% A error), which 5% replay almost entirely prevents. Physical-composition question **not answerable** on this curriculum. Predicted and encoded latents are mismatched (norm 4–8×, cosine 0.2–0.3). | [OC01 final report](experiments/OC01/final_report.md) |
| **LP01 / LP02** (40–42) | Can a latent consistency loss make predicted latents functionally interchangeable with encoded ones? | Similarity achieved, function not. The interchangeability criterion (C1) alone passed in 2/6 primary runs for LP01 and 1/6 for LP02. No run met the full locked rule (interchangeability, information preservation, functional benefit and non-regression on every seed and both tasks), so both were classed "no meaningful compatibility improvement". Investigation closed. | [LP01](experiments/LP01/round41_report.md), [LP02](experiments/LP02/round42_report.md) |
| **JW01** (43–47) | Establish a planning baseline from a released world model; then test experience reuse. | JEPA-WM Push-T **61/96 (63.5%)**, controls 0/96, frozen reproducible manifest; planner cost tracks success (AUC 0.96). Open-loop action retrieval **0–2/96**. Kept as a validated planning reference. | [JW01 final report](experiments/JW01/final_report.md) |
| **ContactWorld** (47) | Foundation for retaining contact-revealed knowledge? | Rejected: goal-image evaluation, Markov models, no hidden physical properties. | [assessment](assessments/contactworld_round47.md) |
| **OpenViTac** (48) | Same question, with property tasks. | Rejected: every property decision is made in contact. Shortcuts in the code (label in the instruction, gripper width, fixed probe order). Direction paused. | [assessment](assessments/openvitac_round48.md) |

## 3. Failed, untested and unresolved hypotheses
- **Failed:**
  - WM01-A: a model-side prospective signal did not beat simple heuristics.
  - OC01: encoder drift is necessary for the forgetting (freezing did not prevent it).
  - LP01/LP02: latent consistency or normalisation does not yield functional interchangeability.
  - JW01: open-loop action retrieval does not transfer to new goals.
  - Failed experiences were not shown to be more informative than successful ones in the retrieval test (0 against 2 of 96). This is absence of supporting evidence at very low success rates, not evidence that the two kinds of experience are equally informative.
- **Untested:**
  - E01 H1, the compact-state regret gap: never decided.
  - Whether LeWM represents damping.
  - Memory-compatibility of LeMémoire-style readers (code was not released).
  - Experience-conditioned predictive reasoning inside a planner.
  - Retention and reuse of touch-revealed properties after contact ends (no resource has the dependency).
- **Unresolved causes:**
  - The E01 neural training failures.
  - WM01-A's weak signal.
  - The post-hoc offset-domination pattern in LP01/LP02.
  - The 23 agent-position-dominated JW01 failures (not pursued, by owner decision).

## 4. Why each direction was rejected
- **E01:** the instrument was built to exhibit the effect, the qualitative result is prior art, and neural feasibility was not established.
- **WM01-A:** the pre-registered criterion was not met. No repair was made, by rule.
- **Memory transfer:** no public implementation existed to evaluate.
- **Continual compositional (Gate A):** online-RL cost of about $200–850 (estimate) was too high, and strong baselines nearly solved the published metrics.
- **OC01:** the composition question was not answerable on the curriculum.
- **LP01/LP02:** the locked rules classed both as no improvement.
- **JW01 retrieval:** the decision rule was not met. The warm-start follow-up was not run (owner decision).
- **ContactWorld and OpenViTac:** no natural post-contact information dependency; reaching one would require environment development and training, with weak expected novelty.

## 5. Reusable scientific assets
- **E01 M1 instrument and exact oracles:** 12 held-out units still sealed, plus the reconstructed Round 6 diagnostic ([M1 report](experiments/E01/m1/report.md)).
- **WM01:** local LeWM PushT inference with hidden-damping paired worlds ([WM01](experiments/WM01/)).
- **OC01:** deterministic drawerpnp data pipeline, baselines and forgetting measurements ([OC01](experiments/OC01/)).
- **JW01:** a frozen 96-episode manifest, a driver that preserves selection on restart, local controls, and per-episode planned and executed actions, costs and outcomes. Together these are a paired evaluation harness for any future Push-T planning intervention ([JW01](experiments/JW01/)).
- **Assessments:** prior-art registers and the two benchmark-dependency audits, including the shortcut checks.
- **Operational:** a supervised single-GPU cloud procedure with numeric completion markers, stall and deadline guards, and verified deletion.

## 6. Methodological lessons
1. **Freezing protocols and decision rules before execution worked.** Every negative result above is interpretable, and none was rescued after the fact.
2. **Check the information dependency and shortcuts in the task implementation first.** Several directions failed at that precondition (OC01 composition, ContactWorld, OpenViTac). Reading the task code was cheap and decisive.
3. **Build a working behavioural baseline before asking how to improve it.** The Round 43 reset produced the programme's only dependable positive baseline.
4. **An effect engineered into an instrument does not independently establish a general scientific finding** (E01). It can validate the instrument or illustrate a known mechanism, but evidence that the effect occurs beyond the construction must come from elsewhere.
5. **Similarity metrics are not function** (LP01/LP02). Simple baselines repeatedly matched or beat model-side signals: action magnitude in WM01-A, replay in OC01, random retrieval in JW01.
6. **Evaluation resolution is bounded by source clustering.** JW01 drew 96 episodes from 21 trajectories. Differences of less than roughly 10 percentage points are unlikely to be resolvable. This is an approximate figure: it comes from the binomial standard error near 64% success (about 5 points) and the wider interval when resampling source trajectories. It is not a formal power calculation; paired comparisons on the same manifest would resolve somewhat smaller differences. Budget for paired designs and independent evaluation data.
7. **Broad ideas were consistently occupied by prior art.** The narrow residual questions were of low expected value. Novelty was never claimed.
8. **Literature read through subagents must be flagged** where it rests on automated summaries. Costs must be labelled as computed, not billed.

## 7. Resource accounting
**Measured.** Cloud figures are computed from billable time at $0.35/h on one RTX A6000 (Thunder Compute) and were not read from billing.

| Item | Billable time | Computed cost |
|---|---|---|
| OC01 (dry run, Rounds 36 and 37) | 3 min 36 s + 43 min 43 s + 43 min 21 s | about $0.53 |
| LP01 | 37 min 59 s | about $0.22 |
| LP02 | 23 min 17 s | about $0.14 |
| JW01 Stage A | 23 min 50 s (about $0.03 lost to a supervision-loop mistake) | about $0.14 |
| JW01 Stage B | 4 h 10 min 20 s | about $1.46 |
| **Total cloud** | about 7 h 06 min | **about $2.49** |

- All instances were deleted, and an empty status was verified each time.
- Local, measured where ledgered:
  - E01: about 0.79 host CPU-hours and 0.49 local GPU-hours for the M2 neural line and its analyses only (Stages 1 to 1c, the design audit, the symbolic memory experiment and the Round 25 frontier). The GPU figure is reconstructed and partly estimated, not ledgered. M1 (1,350 s CPU) and the E0 encoder work (7,890 s CPU) are ledgered separately, so they are not included. All E01 work was local, with no paid compute ([E01 final report](experiments/E01/final_report.md), section on resource scope).
  - WM01-A: about 0.34 CPU-hours.
  - JW01 Round 46: about 29 min wall on the M1.
- Other local work (OC01 data preparation, JW01 manifest and controls, about 4 min wall) was not consolidated into a single ledger.

**Estimates (never spent).**
- Memory-compatibility evaluation: about $10–150.
- Continual-compositional Gate A: about $200–850.
- OpenViTac extension: not estimable.

**Credit.** The owner reported $6.34 at Round 32, all cloud spend came after that, and I never added credit. The remaining balance, about $3.85, is computed only; the owner should read the balance in the Thunder console.

## 8. Current position
No experiment is queued, no infrastructure is provisioned, and no manuscript claiming an original contribution is drafted. The next step is the owner's next scientific direction.
