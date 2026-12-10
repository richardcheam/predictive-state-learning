# Next action

Updated 2026-12-10 (decision log round 26). Update this file with every amendment.

## Current state

- Foundation merged (PR #1; approved foundation `72313a6`, merge `027b670`). Proposal and protocol v0.2.3 approved.
- **M1 complete and independently verified with minor corrections** (PR #3, head `e5056b2`, results source `3f397be`; decision log rounds 16 and 17). Gates: 8 PASS, gate 7 INCONCLUSIVE (56 independent units against 619; statistical claims exploratory by owner decision), none FAIL. PR #3 is **not merged**.
- PR #2 and branch `research/m1-instrument` retired (owner approval, checks in round 17).
- The M2 readiness assessment and the minor documentation corrections are in the follow-up draft PR (branch `research/m2-readiness`, based on `research/m1-clean`): [m2_readiness.md](m2_readiness.md). Verdict: not ready to start M2.
- Authoritative documents: [proposal](proposal.md), [E01 protocol v0.2.3](experiments/E01/protocol.md), [M1 report](experiments/E01/m1/report.md), [gate record](experiments/E01/results.md).



## Round 26 (E01 closed)

- **E01 is terminated as a method-development programme** (owner decision). The broader predictive-state-learning programme remains active; no successor experiment is defined here.
- Final record: [experiments/E01/final_report.md](experiments/E01/final_report.md) (established findings, failed feasibility attempts, unresolved questions, lessons, preserved artefacts and limitations). H1 was neither supported nor refuted. Frontiers in Round 25 are heuristic, not exact optima.
- Termination rests on insufficient expected scientific novelty and experimental feasibility, not solely on training failure.
- **Not authorised:** any further E01 experiment, theory-note development, witness distillation, paid compute, held-out evaluation. PR #4 is prepared for archival review; not merged and not marked ready (owner action).

## Round 25 (scientific reassessment; CPU only)

- The symbolic neural experiment is closed as a failed feasibility attempt; all Round 19 to 24 findings are preserved. No further neural repair or training is authorised.
- Assessment: [m2_round25_assessment.md](m2_round25_assessment.md). Terminal budget-frontier computation (`e01/budget_frontier.py`, results under `experiments/E01/m2/budget_frontier/`): at 2 to 3 bits a prediction-greedy code gains no decision value while a decision-greedy code recovers about 91% to 100% of it with no loss reduction; both coincide only at about 7 bits. Heuristic partitions and a loose certified lower bound, not an exact optimum; terminal, with sequential realisability checked on six partitions only.
- Prior art (arXiv:2611.03414, 2612.15300, Round 6) already establishes the qualitative result; the exact certified spread among prediction-optimal codes is the only residual question, judged low novelty.
- **Recommendation (owner decides): terminate E01 as a method-development programme**, keep the instrument and negative results as a record. Optional bounded follow-on: a theory note after completing the predictive rate-distortion literature search; privileged-distillation diagnostic is a proposal only, not approved.
- Cumulative: about 0.79 host CPU-hours, 0.49 GPU-hours, no paid compute; held-out sealed.

## Round 24 status

- **Symbolic memory experiment executed once; the 0.90 recovery criterion was NOT met.** Main model recovery -1.30 on revealed validation rows (controls -1.35, -1.22, -0.80, all below 0.5 as required). Key colours are not retained even on training rows (za 0.30, zb 0.32, chance 0.25); the code uses 4 distinct final codes and 1.6 bits (extreme levels only, 81% of pre-activations saturated); not a capacity or split limitation. Cause not established. Preflight amendments applied with evidence-based revelation verification (0 conflicts, 0 evidence violations); decision values use realised simulator outcomes. Cumulative memory-experiment CPU 359 s of 1,800 s; no GPU; held-out sealed. Stopped per the no-repair rule.
- Predictive objective: B10 remains the reference; normalisation by current-observation uncertainty does not necessarily equalise the value of remembering different factors; alternatives are exploratory and not approved.

## Round 23 status

- **Symbolic memory experiment prepared and verified; NOT trained** (`research/experiments/E01/m2/memory/memory_protocol.md`). Stopped at the mandatory pre-run verification: two criteria failed (final-step sensitivity 0.0 because the final percept is identical in all 1,040 configurations; label determination equality, 64 cells, caused by the sparse training support); both are mis-specified checks, not model or instrument faults, and per the no-override rule I did not proceed. Verified without training: symbolic percepts carry no hidden factors; constructive witness 6 bits (dev) / at most 7 (full grid) against the 8-bit budget; fixed-prior oracles on revealed validation rows: history 0.5833, current-observation / action-only / state-free 0.375, memory value 0.2083; the current observation carries no information about the hidden factors at the decision step. B10 predictive-class count re-labelled a terminal requirement (not a sequential bound). Predictive objective alternatives: design only (`research/m2_predictive_objective_design.md`). Literature checked by web search: FSQ, predictive state representations, Collins et al., PSRNN. Resources: 12 s host CPU in round 23, no GPU, no training; cumulative about 0.60 host CPU-hours and 0.49 GPU-hours.

## Round 22 status

- **Design audit done (CPU-only, exact enumeration, development data; `research/m2_neural_design.md`).** Stage 1, 1b and 1c closed as failed feasibility experiments. Findings: (1) joint-class generalisation is structurally impossible on revealed rows (the split unit is the class), but per-factor memory and recombination are testable and an oracle factor-wise readout recovers 100% of the memory value on revealed validation rows; (2) B10's objective rewards perceiving the current distractor symbol (80% of its loss, no memory needed) and remembering irrelevant tile colours (96% of the memory reward); key colours are 3.9% of it; the B10 count is a terminal prediction requirement (not a sequential bound; corrected in round 23); (3) the "class-limited ceiling" wording corrected (it is a limit of class-keyed readouts, not of achievable utility). Cumulative: 0.60 host CPU-hours, about 0.49 GPU-hours, no paid compute.
- Proposed design (not implemented): staged perception, retention, composition, prediction, capacity; wide stateless transition over a quantised persistent code. Stopped per the round-22 restrictions.

## Round 21 status

- **Floating-point diagnostic done (Stage 1c).** B10 collapses without quantisation (state spread 0.0, zero gradients from update 50, no gain over the trained constant-state head or ablations). B11 does not collapse (loss to about 1.8 to 2.3, state spread about 0.45) but its validation remembered-factor probes are at or below the majority baselines (za, zb) while training rows are fitted; decision recovery -2.43 (target 0.90). Quantisation is not necessary for B10's failure; for B11 it is implicated in the collapse but not the missing generalisation. Mechanism unproven. Neural design should be reconsidered, not repaired again. Cumulative: 0.60 host CPU-hours, about 0.49 GPU-hours (partly estimated), no paid compute.
- Stopped per the round-21 instruction. Nothing else authorised.

## Round 20 status

- **The single authorised stabilisation (embedding layer norm, no redundant tanh) failed:** both models were aborted at step 200 by the collapse rule (one distinct final code on the fixed panel from step 0). Observed: healthy gradients at step 0, vanishing gradients and saturation within 50 steps. The Stage 1 hypothesis (embedding scale) is not sufficient; the cause is not established. B10 does not beat the constant-state head or its ablations; B11 recovers -0.71 of the memory value (target 0.90); the code carries 0.0 bits about za and zb. Stage 1 and 1b are failed feasibility attempts, not evidence against H1 or theoretical capacity sufficiency. Total expenditure for Stage 1 and 1b, corrected to include every run: 0.54 host CPU-hours, about 0.31 local GPU-hours (partly estimated), no paid compute. One declared deviation (an init-code preflight criterion) is recorded in `stage1b_protocol.md`.
- Stopped per the round-20 stop condition. Nothing else authorised.

## Round 19 status

- **Stage 1 run (one seed per condition, 3,000 steps each, declared in `experiments/E01/m2/stage1_protocol.md`): neural feasibility NOT established.** Both models collapsed to a single code (B11 at chance, B10 reduced to a state-free predictor); diagnosed as a saturated recurrent core caused by unnormalised, rapidly growing frame embeddings (final-checkpoint gradient norm exactly 0). Expenditure: 0.52 host CPU-hours, about 0.29 local GPU-hours, no paid compute. E0 accepted by the owner as sufficient for Stage 1 as an explicit limitation (verdict unchanged). No architecture change, sweep, Stage 2, held-out evaluation or generator change.
- Proposed, not authorised: one declared stabilisation of the first implementation (embedding normalisation, single bounding in the quantiser, collapse-abort rule), same budgets, one seed.

## Round 18 status

- **M1 closed:** PR #3 merged into `main` as `d0577f6` after the round-18 corrections (code and final cold run `f8af68c`, 61 tests passed at the same commit, artifacts `a2b9c28`, report text `4cbf7a9`) and a third independent verification (verified with minor corrections). Previous head: tag `m1-verified-e5056b2`. Gate 7 INCONCLUSIVE and the audit limits (M1 report) stand.
- **E0 repair done** (readiness section 8): valid-observation interventions pass for floor and distractor targets; the instrument has only four distinct key images (one per colour, identical in training and validation), so S1 is not evaluable and single-cell off-target invariance cannot be tested for keys. **E0 is inconclusive for keys; Stage 1 not started.** Total E0 expenditure: 5,432 s wall, 11,790 CPU-s (3.27 CPU-hours), no paid compute.
- Readiness document corrected again (statuses, tie-aware invariance, sensitivity restricted to disjoint optimal sets, no causal claim in 5F, log K definition and constant targets, train-support versus validation-only oracle). Stage 1 design declared but not run: `experiments/E01/m2/stage1_protocol_proposal.md`.

## Authorised

- CPU-only M1 implementation and analysis under protocol v0.2.3; M1 audit hardening; the E0 encoder check and hardware profile (limited supervised training, development units only, local hardware) - all completed.

## Not authorised

- Any further Stage 1 training or repair cycle (including the quantiser-free control until approved), Stage 2, balanced-weighting experiments, new learning mechanisms, generator expansion, held-out model evaluation, paid compute, manuscript submission or release.

## Next action

Owner decision on what the failure means: the memory instrument is well-posed (witness 6 bits, oracle recovery 1.0) but a neural network trained as specified did not retain the key colours even on training rows. Options are to stop the neural line, or to authorise a reconsideration of the training setup as a new design (not a repair): the diagnosis in readiness 8g and `memory_main_diagnosis.json` shows saturated, extreme-level codes. Review `m2_readiness.md` and PR #4.

## Open before M2

The M2 requirements in protocol §8, including full-text review of LRC-JEPA and MEMAUDIT, plus hardware verification (decision log round 9), and completion of the E0 dependence checks (the encoder separates all four target types; see readiness section 8).
