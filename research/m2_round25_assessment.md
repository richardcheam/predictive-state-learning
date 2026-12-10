# Round 25 — scientific reassessment (CPU only, no training)

Status: assessment. Date 2026-12-10. The symbolic neural experiment (Round 24) is closed as a **failed feasibility attempt**; all findings from Rounds 19–24 are preserved unchanged. No neural training, architecture implementation, generator change, paid compute or held-out access in this round.

## 1. Question

Can the finite-state instrument separate **objective-induced information loss** (the prediction objective itself favours the wrong content under a budget) from **neural optimisation failure** (a good solution exists and the learner does not find it)? Specifically, how do best prediction, best decision value, and decision value among prediction-optimal or near-optimal representations relate under one fixed memory budget?

## 2. What is already established (do not repeat)

- **Round 6 diagnostic** ([spec](experiments/E01/round6_diagnostic_spec.md); exact enumeration of all 256 and 65,536 encoders on three binary variables, four queries). Frequency-weighted prediction-optimal encoders reach downstream accuracy 1/2 (B=1) and 2/3 (B=2), against 3/4 and 1 for the task-aware oracle; uniform weighting gives 5/8 to 3/4 across tied optima at B=1 and 1 at B=2. So both claims asked about here, a prediction-optimal code can be decision-poor, and decision quality varies among tied optima, are already exact results on a toy. They concern a loss-weighting mismatch on a three-bit input, not histories or sequential memory.
- **Round 22 audit.** The distractor holds about 80% of the B10 loss and is resolved by the current frame; key colours are 0.7% of total loss; the terminal predictive-class requirement is 190 classes (7.57 bits) on train. This is a terminal prediction requirement, not a sequential-memory bound.
- **Round 23–24 witness.** A time-indexed greedy machine realises the decision values exactly with 6 bits on development configurations (at most 7 on the full grid).
- **Round 24.** The learner failed even on training rows (recovery −1.30; 1.6 of 8 bits used), so optimisation failure is observed. Its cause is not established.

## 3. Exact investigation: tractability and what was done

**Setting (terminal relaxation).** A B-bit code is a partition of the training population's histories into at most 2^B cells (718 distinct histories, 190 predictive classes, 880 training configurations). Prediction loss is the world part of the B10 loss (carry, front key, front floor, each normalised; the distractor is excluded because the current frame resolves it). Decision value is the mean realised utility of the best single decision per cell over the six observation-measurable objectives. **This is terminal compression, not sequentially realisable memory.** Realisability was checked separately (below).

**Tractability.**
- Exact optimisation over partitions of 190 classes into k cells is a clustering problem. Brute force is impossible (S(190,4) is astronomically large), and the problem is NP-hard in general. An exact solution may still be reachable with branch-and-bound or integer programming exploiting the structure, but that was **not attempted**; I do not claim tractability beyond what was computed.
- Computed instead: (a) fixed-structure and agglomerative (Ward-style) greedy partitions for each objective, which give **achievable** values; (b) a certified **counting lower bound** on prediction loss, using I(Y; cell) ≤ min(ln k, I(Y; history)); (c) the fine-partition decision value as a certified **upper bound** on value; (d) 36 randomised near-optimal greedy runs.
- Greedy results are not optima. The lower bound on loss is loose at small k (0.0012 certified at k=4 against 0.0055 achieved by greedy).

**Results** (training population; state-free: loss 0.0277, value 0.4015; full history: loss 0.0012, value 0.5409; the memory value is 0.139).

| budget (cells) | prediction-greedy: loss / value | decision-greedy: loss / value | certified loss lower bound |
|---|---|---|---|
| 2 (1 bit) | 0.0091 / 0.4015 | 0.0277 / 0.5042 | 0.0027 |
| 4 (2 bits) | 0.0055 / 0.4015 | 0.0275 / 0.5292 | 0.0012 |
| 8 (3 bits) | 0.0022 / 0.4015 | 0.0271 / 0.5405 | 0.0012 |
| 16 (4 bits) | 0.0018 / 0.4125 | 0.0262 / 0.5409 | 0.0012 |
| 32 (5 bits) | 0.0016 / 0.4811 | 0.0257 / 0.5409 | 0.0012 |
| 64 (6 bits) | 0.0014 / 0.5318 | 0.0234 / 0.5409 | 0.0012 |
| 128 (7 bits) | 0.0013 / 0.5409 | 0.0067 / 0.5409 | 0.0012 |

Observations:
1. **Budget conflict.** At 2 to 3 bits the prediction-greedy code reduces loss by 80% to 92% relative to state-free but gains **no** decision value (0.4015, equal to no memory). The decision-greedy code at 2 bits reaches 0.529 (about 91% of the 0.139 memory value) while its prediction loss stays within 1% of state-free. Both are achievable, so the conflict is real on this population, not an artefact of a bound.
2. **Convergence.** Decision value is fully reached at 4 bits (k=16) by the decision code, but the prediction code needs 7 bits (k=128) to reach it. This matches the terminal predictive-class requirement above.
3. **Near-optimal prediction.** Among 36 randomised greedy runs whose merges were within 5%, 25% or 100% of the cheapest merge, value was pinned at 0.402 for k ≤ 8, and varied by about 0.02 to 0.05 at k = 16 to 64 (e.g. 0.411 to 0.434 at k=16; 0.46 to 0.49 at k=32), with loss within about 16% of the greedy loss (k=4) and 3% or less at k ≥ 16. So in the sampled set, poor decision performance is the usual outcome at small budgets, not one of many equally likely outcomes. This is a **sample from one heuristic family, not an enumeration**, and the near-optimality criterion is relative to the merge cost, not to the total loss.
4. **Sequential realisability.** For k = 4, 16 and 64, both the prediction-greedy and the decision-greedy partitions are exactly realised by the time-indexed greedy machine with exactly k states, equal to the lower bound (checked with the M1 sequential-bound machinery). So on these partitions terminal compression coincides with sequential memory. This is not claimed for other partitions.
5. **Factor-subset codes.** Of the 32 subsets of {layout, za, zb, tile colours}, tile colours are not determined by history in this population, so any subset containing them is a configuration oracle, not a code. The admissible subsets are flagged in the JSON (`valid_history_function`). The "factor" partitions that include tile colours have smaller loss than the greedy codes at the same cell count (e.g. 0.0033 at 4 cells) precisely because they are not realisable; they were **not** used as evidence.

**Interpretation limits.** The distractor was removed from the loss by construction, so the strongest form of the conflict (the 80% distractor) is excluded; what remains is the smaller world-content loss, where key colours carry about 0.7% of the original total loss (3.9% of memory-requiring reward). The population, instrument and objective were designed with this conflict in mind, so the finding is a property of the instrument, not evidence about learned representations. It does **not** isolate optimisation failure from objective-induced loss for the neural models: the Round 24 learner was trained with factor supervision (not the B10 objective) and failed to retain key colours even on training rows, so its failure cannot be attributed to the prediction objective; the two failure sources remain confounded for B10-trained learners, which were not tested on this instrument.

## 4. Prior-art reassessment

Read this round (HTML versions; parts unread are listed):

- **Kutay, Eryilmaz, Shroff, arXiv:2611.03414** (NeurIPS 2026, submitted 2 Nov 2026). B-bit finite-state controllers; Theorem 1 gives a Fano-type lower bound on value loss for any B-bit controller via "decision witnesses", tight in a beacon-tracking example (Prop. 1); Theorem 2 upper-bounds the gap of the RECAP design in total-variation quantisation terms; the design objective mixes predictive TV terms with an action-regret term, and its predictive-only baselines "recover little of the gap". It names the full rate-distortion curve as future work and proves no prediction-versus-value gap theorem. (The theorem formulas were read from a partially garbled extraction; Appendices C to F were not verified.) **Consequence:** a decision-relevant compression lower bound under a bit budget, with a tight example, is already published. The constructive-witness idea in our instrument is close in spirit to their "decision witness".
- **Baumgartner et al., arXiv:2612.15300** (submitted 9 Dec 2026, under review at L4DC 2027). Predictive initialisation of finite-state controllers by EM on observation and reward likelihood, followed by policy iteration. No theorem links predictive accuracy to value; the discussion states that the predictive objective "does not necessarily preserve the information most useful for control" and shows in a distractor T-maze that repeated distractors divert a 2-state memory from the cue (Fig. 6, which I could not read). **Consequence:** the exact phenomenon we are asking about, with predictable distractors, is already reported empirically in the closest recent paper.
- **Cited from earlier rounds or from memory, not re-verified this round:** approximate information states (Subramanian et al., 2022, as cited by 2612.15300); objective mismatch (Lambert et al., arXiv:2002.04523); distractor-robust pixel control (Tomar et al., arXiv:2111.07775); reward-predictive clustering (Lehnert et al., arXiv:2211.03281); the predictive-information and information-bottleneck lineage (Tishby–Pereira–Bialek; Bialek–Nemenman–Tishby on predictive information; Still on predictive rate-distortion; Littman–Sutton–Singh on predictive state representations, verified in Round 23). A systematic search of predictive rate-distortion and decision-relevant bottleneck work was **not** completed in this round; any claim that the question is open in that literature is therefore provisional.

## 5. Reasons to reject the direction (sought actively)

1. **The qualitative answer is known.** Round 6 gives it exactly on a toy; 2612.15300 reports it for a distractor T-maze; 2611.03414 provides budgeted lower bounds with tight examples; the objective-mismatch and distractor literature covers the learned case. A finite-instrument frontier adds scale, not a new phenomenon.
2. **Worst-case answer is trivial.** For arbitrary decision tasks, a prediction-optimal code can be made decision-useless by adding a predictable nuisance, and a decision-optimal code can be made prediction-poor by construction. Whether it "must" happen is answered by construction for any instance; only a characterisation of **when** it happens could be new, and none was derived.
3. **Designed-in result.** The instrument was built so that decisions depend on a small, rarely tested part of the history. Finding the conflict there is expected.
4. **Terminal versus sequential.** The frontier computed is terminal; sequential realisability was verified only for six partitions. Exact sequential optimisation is a harder problem (machine minimisation under a constraint on the cell function), which the literature (finite-state controllers for POMDPs) already addresses.
5. **Does not answer the neural question.** Showing that a good code exists says nothing about whether gradient training on a quantised recurrent state can find it, which is what E01 needed.
6. **Exactness not achieved.** The reported frontier is bracketed by a loose lower bound and greedy upper bounds; an exact frontier would need additional machinery.
7. **Scale.** 52 development units, 880 training configurations, one environment; any generalisation claim would be unsupported.

## 6. Potential contribution that remains

Modest and conditional. The only part not obviously covered is an **exact, certified characterisation of the decision-value spread among all prediction-optimal codes** under a bit budget in a family of structured instances, including the sequential (not only terminal) case, with a statement of when the spread is large. That is a theory-plus-exact-computation note, not a representation-learning method. It would need (i) a completed literature search of predictive rate-distortion and decision-relevant bottleneck work, (ii) an exact solver (ILP or branch-and-bound) for the terminal problem and an argument for the sequential one, and (iii) a family of instances rather than one engineered one. Given reasons 1 to 3, I judge the novelty as low and the expected venue as a workshop appendix at best.

## 7. Future neural design — proposal only (not approved, not implemented)

**Supervised distillation of the constructive transition.** The existing witness defines a deterministic machine (state set, transition, readout) that attains the decision values with 6 bits. A neural learner could be trained to reproduce that machine's **state sequence** (privileged supervision: the target code at each step is the witness state index, or the witness transition table), instead of relying on backpropagation through discrete states. Uses: a diagnostic of whether the architecture and quantiser can represent and learn a known-good transition; localising the failure to credit assignment through discrete states versus architecture or inputs. **This is privileged supervision (it uses the witness, which is built from configuration identity and the decision structure) and is not a proposed scientific contribution; any result must be labelled as such and cannot support H1.** Required controls if ever approved: the same supervision with shuffled targets; held-out units; target codes from a non-decision-aware machine; evaluation of decisions from the learned code alone.

## 8. Recommendation

**Terminate E01 as a method-development programme; do not pursue the exact frontier as a standalone contribution.** Reasons: the central qualitative result is already established in the closest literature and in our own Round 6 diagnostic; the instrument's engineered conflict gives an expected finding; the neural feasibility attempts (Rounds 19 to 24) failed under their pre-registered criteria; and the remaining open questions (exact certified spread; sequential case) are theoretical and of low expected novelty. Retain the instrument, the oracle machinery and the negative results as a documented technical record. If the owner wants a bounded follow-on, the lowest-cost option is a theory note on the spread among prediction-optimal codes after completing the literature search above; the privileged-distillation diagnostic is a possible engineering check, not a research direction. This recommendation is the owner's decision to take.

## 9. Resources

Frontier computation: 339 s host CPU (ledgered), no GPU, no paid compute. Cumulative about 0.79 host CPU-hours and 0.49 GPU-hours (`experiments/E01/m2/budget_frontier/resource_accounting_round25.json`). Held-out manifest not opened; test units not enumerated (`test_units_enumerated: 0`). Code: `e01/budget_frontier.py`; results: `experiments/E01/m2/budget_frontier/budget_frontier_results.json`.
