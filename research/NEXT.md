# Next action

Updated 2026-12-10 (decision log round 23). Update this file with every amendment.

## Current state

- Foundation merged (PR #1; approved foundation `72313a6`, merge `027b670`). Proposal and protocol v0.2.3 approved.
- **M1 complete and independently verified with minor corrections** (PR #3, head `e5056b2`, results source `3f397be`; decision log rounds 16 and 17). Gates: 8 PASS, gate 7 INCONCLUSIVE (56 independent units against 619; statistical claims exploratory by owner decision), none FAIL. PR #3 is **not merged**.
- PR #2 and branch `research/m1-instrument` retired (owner approval, checks in round 17).
- The M2 readiness assessment and the minor documentation corrections are in the follow-up draft PR (branch `research/m2-readiness`, based on `research/m1-clean`): [m2_readiness.md](m2_readiness.md). Verdict: not ready to start M2.
- Authoritative documents: [proposal](proposal.md), [E01 protocol v0.2.3](experiments/E01/protocol.md), [M1 report](experiments/E01/m1/report.md), [gate record](experiments/E01/results.md).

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

Owner decision: approve (or amend) the two corrected pre-run criteria in `memory_protocol.md` (a: mean sensitivity over steps 0..T-1; b: script labels never earlier than any configuration's group time). With approval, the four models (main, current-observation-only, action-only, colour-blind) train within the declared 0.5 CPU-hour budget and the 0.90 recovery criterion is tested; otherwise stop. Review `m2_readiness.md` and PR #4.

## Open before M2

The M2 requirements in protocol §8, including full-text review of LRC-JEPA and MEMAUDIT, plus hardware verification (decision log round 9), and completion of the E0 dependence checks (the encoder separates all four target types; see readiness section 8).
