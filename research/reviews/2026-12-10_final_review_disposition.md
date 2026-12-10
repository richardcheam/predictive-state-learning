# Disposition of the final pre-approval review

- Date: 2026-12-10
- Review: `research/reviews/2026-12-10_final_preapproval_review.md` (review of commit `b727a1c`), kept unchanged as a historical record.
- Adjudication: by the owner, with ChatGPT as a second reviewer. This record summarises the decisions; it does not reproduce private correspondence.
- Outcome: verdict **READY WITH MINOR CORRECTIONS** accepted. The research direction, overall programme and M1 methodology are substantively accepted for final proposal preparation. Implementation is **not** approved.
- Implemented in: E01 protocol v0.2.3, `research/proposal.md`, charter, literature register, decision log round 13 and the new `research/NEXT.md`.

## Finding dispositions

| Finding | Disposition | Where implemented | Modification to the review's recommendation |
|---|---|---|---|
| 1. Predictive-to-decision sufficiency condition too weak | Accepted, extended | Protocol §3, §4, §7; proposal §4.4, §4.5, §5, §6.1, §6.4, §11 | Strict condition: for each candidate, a common function of its future observations only (not of o_T or other history). Weaker alternative: an identical conditional **joint** outcome distribution within each predictive class, checked by enumeration. Observation-measurable outcomes are used for H1–H3; others are a separately reported diagnostic of fundamental predictive insufficiency. An exact predictive-insufficiency loss V(h_T) − V(π) is added as a reported quantity, not a gate. |
| 2. H1 acceptance rule vs. power; normalized regret; primary cell | Accepted, extended | Protocol §7, §9, §10 (gate 7); proposal §5, §6.4, §11 | Five quantities distinguished (Δ_min, detection criterion, practical significance criterion, equivalence margin, planning effect). The point-estimate requirement is retained, and power is computed for the complete rule: about 50% at Δ_min regardless of n; about 619 instances at δ_plan = 0.10; about 3,426 for an equivalence conclusion (worst-case variance, no clustering). Ordered, exhaustive decision table including reversed and inconclusive outcomes. Normalized regret is defined as regret divided by the bank's utility range. Exactly one primary cell, selected on development evidence among eligible cells (D_dist > 0, binding capacity with a witness, non-empty observation-measurable evaluation set) and locked before confirmatory evaluation. |
| 3. Distractor predictability conflated with storage demand | Accepted, **modified** | Protocol §2, §4, §7 (H2), §10 (gate 6); proposal §4.4, §5, §11 | Quantity, predictability, predictive information demand and capacity are distinguished. Demand is D_dist, the excess of R_pred over a matched distractor-free support, which depends on the horizon. The review's suggestion of library entry and phase entropy as a possible measure is **not adopted**: that entropy is reported but not equated with necessary predictive memory. H2 becomes an interaction between demand and binding capacity. If predictability cannot be separated from demand, claims are restricted to demand. |
| Capacity feasibility (should fix before M2) | Accepted, **modified** | Protocol §4, §7, §10; proposal §4.4, §6.3 | Binding levels require a constructive witness (an explicit time-indexed machine within budget, with its decision value). The review's expectation that the gap "should vanish" at non-binding capacity is **not adopted**: a learned model can keep residual regret at any budget, and B10 measures it. Theoretical state-machine capacity is distinguished from learned capacity. |
| Missing budget-matched supervised control | Accepted | Protocol §8 (B11); proposal §6.3 | Labelled as a privileged-supervision diagnostic, not an objective-free baseline. |
| H3(b) balanced weighting undefined | Accepted | Protocol §8 (requirement 4) | Definition required before M2, including any privileged information used to identify distractors or relevant targets. |
| Tuning parity | Accepted | Protocol §7 (H3), §8 (requirement 5) | |
| LRC-JEPA, MEMAUDIT full text | Accepted | Literature register; protocol §8; charter; proposal §12 | Required before M2 approval; not done. |
| Positive control fit | Noted | — | Left to M1: gate 3 already requires EVM > 0 on a positive control, and the M1 report must state how MemoryEnv is mapped into the framework or replaced by an in-generator memory family. |
| Support size / instance supply | Accepted | Protocol §10 (gate 7, fallback); proposal §13 | Gate 7 now reports against the revised planning figures; insufficient supply falls under the bounded fallback. |
| Distractor placement | Accepted | Protocol §2 | An observation overlay is allowed if declared. |
| Seed aggregation | Accepted | Protocol §9 | Provisional method specified; locked with the thresholds. |
| Readout interface | Accepted | Protocol §4, §8 (requirement 8) | Declared before M2, consistent with R_term⁰ or R_term and o_T-refined predictive classes. |
| High-capacity in-architecture reference | Accepted | Protocol §8 (B10) | Regret not assumed to vanish. |
| Effort estimate and fallback | Accepted | Proposal §10.1, §11.1; protocol §10 | Bounded fallback: diagnose, at most one simplification or alternative environment, then stop for owner review. |
| Continuity | Accepted | `research/NEXT.md`; proposal §12 | Earlier undated rounds and private correspondence remain as recorded; no source exists to reconstruct them. |

## Points where the implementation goes beyond the adjudication instructions

1. **Predictive-insufficiency loss.** V(h_T) − V(π), computed with a Bayes policy on the predictive class, quantifies the separately reported diagnostic exactly. It is a reported quantity, not a gate.
2. **Joint distributions in the weaker condition.** The adjudication allowed "an identical conditional outcome distribution". This is stated for the joint distribution of the features a utility uses, because identical marginals do not preserve decisions for non-additive utilities.
3. **o_T and the R_term variant.** Outcome functions φ never use o_T. When the readout also receives o_T (R_term), the decision-class count is compared with predictive classes refined by o_T.
4. **Planning effect value.** δ_plan = 2·Δ_min = 0.10 is a provisional design assumption chosen here, not a prediction; it is revisited with development evidence.
5. **Effort estimates** are uncalibrated and were drafted without data on the owner's availability.

## Remaining uncertainties

- Whether MiniGrid can give non-zero D_dist with unchanged decision requirements and a useful observation-measurable utility family. This is gate 6, and the fallback applies if not.
- Whether predictability can be separated from demand; if not, H2 claims narrow.
- Whether constructive witnesses exist below the predictive requirement at tractable sizes.
- Whether learned recurrent models can use budgets that time-indexed machines can (M2: B10, B11).
- The actual variance, clustering and seed effects behind the power figures.
- Full texts of LRC-JEPA and MEMAUDIT. The full texts of the five compared papers were read by the previous session, not by the final reviewer.

## Blockers

- Before M1 implementation: explicit owner approval of the final proposal and authorisation of implementation.
- Before M2: the M1 gate passed and reviewed, plus the recorded M2 requirements (protocol §8).
