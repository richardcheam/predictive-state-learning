# E01 final research report

Status: **E01 terminated as a method-development programme** (owner decision, Round 26, 2026-12-10). The broader predictive-state-learning programme remains active. This report is a concise record; detailed evidence is in the files cited. H1 was **neither supported nor refuted**.

## 1. What E01 was

A controlled study of compact predictive states under capacity competition in a MiniGrid-derived instrument (protocol v0.2.3): can a bounded persistent state, trained on prediction before the decision objective is known, retain the information that later decisions need when predictable distractors compete for the same budget? Hypothesis H1 concerned whether a proposed predictive objective would outperform baselines under such budgets. No H1 test was run: it required a functioning neural memory baseline, which was never obtained.

## 2. Established findings (instrument and exact analysis)

Scope: the constructed instrument only, development data, one environment. No claim extends to learned representations in general.

- **Instrument (M1; PR #3, merged `d0577f6`).** Eight gates passed, gate 7 inconclusive (56 independent units against 619 required; statistical claims exploratory by owner decision), none failed. Independently verified with minor corrections ([M1 report](m1/report.md), [gate record](results.md)). 52 development units, 1,040 configurations; validation 8 units; 12 held-out units were **never opened**.
- **Round 6 finite-state diagnostic** (reconstructed, exact rational enumeration; [spec](round6_diagnostic_spec.md)): on a three-bit toy, frequency-weighted prediction-optimal encoders reach downstream accuracy 1/2 (B=1) and 2/3 (B=2) against 3/4 and 1 for the task-aware oracle; uniform weighting spans 5/8 to 3/4 across tied optima at B=1. Reconstruction, not recovered original code.
- **Structure of the instrument** (Round 22 exact audit, [design note](../../m2_neural_design.md)): the distractor symbol holds about 80% of the B10 loss and is resolved by the current frame; key colours are 0.7% of total loss; joint-class generalisation on revealed rows is structurally impossible under the split; the terminal predictive-class requirement is 190 classes (7.57 bits) on train. This is a terminal prediction requirement, not a sequential-memory bound (earlier wording was corrected in Round 23).
- **Constructive witness** (Rounds 23–24): a time-indexed greedy machine realises the decision values exactly on all 1,040 development configurations with 56 terminal classes (6 bits); the full grid needs at most 7 bits by a counting argument.
- **Fixed-prior oracles on revealed validation rows:** V_h 0.5833; V_o = V_a = V_0 = 0.375; memory value 0.2083. The final percept is identical across all configurations, so the current observation carries no decision-time information.
- **Terminal budget frontier (Round 25; heuristic, not exact).** On the 880-configuration training population (190 predictive classes), greedy partitions give *achievable* values: at 2–3 bits a prediction-greedy code reduces world-prediction loss by 80% to 92% but yields no decision value above the no-memory level (0.4015), while a decision-greedy code recovers about 91% to 100% of the 0.139 memory value with loss near the state-free level; the two coincide at about 7 bits. These are **heuristic frontiers**: the only certified quantity is a loose counting lower bound on loss (0.0012 against 0.0055 achieved at 2 bits) and the fine-partition value as an upper bound. Exact optimisation was not attempted and is not claimed. Terminal compression was shown sequentially realisable for six partitions only. A sample of 36 randomised near-optimal runs is a sample, not an enumeration. The instrument was designed to contain this conflict, so the result describes the instrument, not learned systems. ([assessment](../../m2_round25_assessment.md); [results](m2/budget_frontier/budget_frontier_results.json)).

## 3. Failed hypotheses and feasibility attempts (neural line; all negative, none repaired beyond what was authorised)

| Attempt | Result | Evidence |
|---|---|---|
| E0 encoder check and repair | Passed for floor and distractor targets; only four distinct key images, so key-cell invariance not evaluable (owner-approved limitation) | `m2/e0_*`, readiness §8 |
| Stage 1 (B11 8-bit, B10 10-bit, one seed) | Both collapsed to one code; B11 recovery −0.71 (target 0.90) | `m2/stage1/` |
| Stage 1b stabilisation (embedding LayerNorm, single bounding) | Aborted at step 200 by the collapse rule | `m2/stage1/`, `m2/stage1b_protocol.md` |
| Stage 1c float diagnostic (no quantiser) | B10 collapsed anyway; B11 stayed alive without generalising memory | `m2/stage1/`, `m2/stage1c_protocol.md` |
| Symbolic memory experiment (factor supervision, wide stateless transition, 8 bits, one run) | Recovery −1.30 vs 0.90; key colours not retained even on training rows; 4 distinct final codes; extreme levels only | `m2/memory/` |

Round 24's two preflight criteria had first failed in Round 23 (final-step sensitivity; group-vs-script equality) and were amended with owner approval, original failures retained. The cause of the training failures is **not established**: saturation and low code diversity were observed, not shown to be causal.

## 4. Unresolved questions

- Whether any quantised recurrent state trained end to end can retain compositional key information in this instrument (never achieved).
- Whether a prediction-trained representation would lose the decision-relevant content under a budget in a *learned* setting (untested: the one learner that reached a recovery test was factor-supervised, not B10-trained).
- Exact, certified decision-value spread among prediction-optimal codes, including the sequential case (not computed; judged low novelty).
- H1 itself.

## 5. Why E01 is terminated

The decision rests on **insufficient expected scientific novelty and experimental feasibility**, not solely on training failure.
- *Novelty.* The qualitative result (prediction-optimal compact codes can be decision-poor; decision quality varies among tied optima) is established in Round 6 and in the closest recent work: arXiv:2611.03414 (decision-witness Fano lower bound under B bits, tight example) and arXiv:2612.15300 (predictable distractors diverting predictive memory; empirical, no theorem). Predictive rate-distortion and decision-relevant bottleneck literature was cited from memory and not systematically searched, so openness claims there are provisional.
- *Feasibility.* The instrument has structural limits (four key images; split makes joint classes unseen; 56 independent development units), the end-to-end learner failed in Stage 1b, Stage 1c and the symbolic experiment, and the remaining questions need either new instruments or theory-only work of low expected novelty.
- Training failure is evidence on feasibility but was not the sole reason.

## 6. Lessons learned

1. Write mandatory preflight criteria before running, honour them without override, and amend them only with approval and with the original failure retained; this caught two mis-specified checks before spending compute.
2. Verify oracle definitions against the support: validation-support-dependent oracles produced artefacts until fixed-prior oracles were used.
3. Distinguish terminal compression from sequentially realisable memory; the "B10 at 10 bits does not bind" claim was withdrawn.
4. Separate observed failures (saturation, collapse) from hypothesised causes.
5. A constructive witness, ledgered resource accounting and sealed held-out data made negative results trustworthy and reproducible.
6. Stop rules: each failure was stopped rather than repaired, which kept cumulative cost small (about 0.79 host CPU-hours, 0.49 GPU-hours, no paid compute).

## 7. Preserved artefacts and limitations

- **Code:** `e01/` (generator, inference, oracles, gates, neural stages, symbolic memory, audits, frontier). **Results and protocols:** `research/experiments/E01/` (M1, `m2/stage1`, `m2/design_audit`, `m2/memory`, `m2/budget_frontier`), each with `ledger.jsonl` and resource accounting. **Provenance:** [decision log](../../decision_log.md) Rounds 1–26; [`reconstructed_unledgered_runs.json`](m2/stage1/reconstructed_unledgered_runs.json) records runs whose ledger rows were reconstructed.
- **Limitations:** single instrument; single seeds; resource figures partly reconstructed (stated in the accounting files); Round 6 is a reconstruction; several references cited from memory; some theorem text of 2611.03414 read from a partly garbled extraction; the held-out split was never evaluated, so no held-out claim exists.
- **Not preserved (by design):** virtual environments, checkpoints (`checkpoints_e0/`, `checkpoints_stage1/`), caches and bytecode, all excluded by `.gitignore` and untracked.
