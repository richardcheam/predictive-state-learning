# Final pre-approval review: E01 protocol v0.2.2 and research proposal

- Date: 2026-12-10 (session date; requested as a review of the 2026-12-09 record)
- Reviewer: Claude Sonnet 5.5 in Claude Code, acting as a fresh independent reviewer at the owner's request, consulting an Opus 5.5 advisor model during the review.
- Scope: `research/` on `research/foundation` at commit `b727a1c` (PR #1): proposal, charter, literature register, decision log, E01 protocol v0.2.2, Round 6 specification, `results.md`, and both earlier review records.
- Mode: read-only. No files were changed, nothing was implemented, and nothing was committed during the review.
- Status: recorded below as delivered in the session, lightly edited for formatting and length only; the findings and their substance are unchanged. The adjudication and the corrections are in `2026-12-10_final_review_disposition.md`. Some recommendations here were modified by that adjudication. Two are explicitly overridden: using library-entry entropy as distractor information, and expecting the gap to vanish at non-binding capacity.

## Check levels

| Item | Level |
|---|---|
| Round 6 expected values | Independently recomputed: all 256 and 65,536 encoders enumerated with exact rational arithmetic; every value in the specification reproduced (throwaway script, not in the repository) |
| CALI, CLWM, LATER, Jeen et al. 2025, Ni et al. 2024 | Abstract pages fetched; titles, authors, versions and dates match the register; abstract claims consistent with the register's summaries. Full texts **not** read by this reviewer |
| Mathematics of protocol §3–§4 and statistics of §9 | Checked by derivation; the power statement checked numerically |
| E01 implementation | None exists; nothing run |

## Verdict: READY WITH MINOR CORRECTIONS

No blocker. The programme is coherent and M1's deliverables do not depend on the H1–H3 statistics. Three corrections are required before owner sign-off (items 1–3); all are fixable in the text.

## Required corrections (before owner sign-off)

**1. The predictive-to-decision sufficiency step is stated too weakly (proposal §4.4, protocol §4).**
- The condition "outcome is a function of the history and the candidate's future observations" does not imply R_term⁰ ≤ R_pred. If y depends on the history, two histories in one predictive class can have different outcomes. The correct condition is that the outcome is a function of future observations alone. Proposal §13 already words it that way, so the two sections are inconsistent.
- "A decision gap… must therefore come from approximation" is stated unconditionally but holds only under that condition.
- Declared features such as "door i open at end" may not be visible in the 7×7 egocentric view at the candidate's end. Then an exact predictive state is not decision-sufficient, and an H1 gap would not mean approximation loss.
- There is no risk row (§11) for this.
- Fix: correct the condition and make the inference conditional; restrict features to observation-measurable ones, or stratify by measurability. Not an M1 blocker, because M1 records the condition per feature.

**2. The H1 acceptance rule has about 50% power at the planning effect (protocol §9, proposal §5).**
- "Supported" requires a lower bound above 0 and a point estimate of at least Δ_min. If the true gap equals Δ_min, the point estimate clears Δ_min only about half the time, so power is about 50%, not 80%. The n ≈ 2,500 figure powers only the test against zero.
- Fix: require the lower bound to clear a threshold, or plan for a true gap larger than Δ_min.
- Also state which single cell (distractor load, predictability, capacity) is the primary H1 cell; "pre-declared levels" is ambiguous.
- "Normalized regret" is never defined.

**3. "Distractor predictability" is defined in a way that undercuts H2 and gate 6 (protocol §2, §7, §10).**
- The mean next-step conditional entropy of deterministic library sequences is near zero once the entry is identified.
- What competes for the budget is the number of bits a predictor must carry, meaning the distractors' share of R_pred. Short periodic sequences are highly predictable but need few bits, and long aperiodic ones need many.
- Library composition therefore moves predictability and carried bits together, and H2's direction does not follow cleanly from the mechanism.
- Fix: define distractor information as a separate controlled quantity, such as H(entry, phase) or the distractors' excess in R_pred, and state H2 in terms of it, before the M1 gate is reviewed.

## Should fix before M2 (not blockers)

- **Capacity feasibility.**
  - H1 levels should be at or above the sequential-memory upper bound, log₂ max U_t; otherwise the gap holds by construction.
  - Add a negative control: at B ≥ R_pred the gap should vanish at any distractor load.
  - The capacity contrast in H2 is nearly tautological; the interaction (predictability matters only where B binds) is the discriminating test.
- **Missing control.** Add a compact state at budget B trained with fact or decision supervision, the analogue of Round 6's task-aware oracle. Without it, an H1 gap can't be separated from a budget no method could use. B8 has no budget, and every H3 remedy is label-free.
- **H3(b).** "Balanced weighting" is undefined without knowing which cells are distractors. Round 6 was label-using, so it illustrates how a budget is allocated, not objective-withheld pretraining. Define the E01 analogue before locking thresholds.
- **Tuning parity.** H3 concludes that a remedy fails to close the gap, which invites strawman remedies. Use an equal tuning budget per method and report it.

## Optional improvements

- **Abstract-only overlaps.** LRC-JEPA (competition between dynamics and predictable context) and MEMAUDIT (exact oracles, budget fixed before the query) overlap elements of the claimed combination; give them a full-text check before M2.
- **Positive control.** Stock MemoryEnv may not fit the objective, bank and script framework. A built-in memory family versus a visible-fact family would serve as the positive and non-memory controls.
- **Support size.** An enumerable support limits distinct held-out groups. Gate 7 measures this but states no fallback.
- **Distractor placement.** "Dedicated cells in the egocentric view" probably needs an observation overlay rather than in-world cells.
- **Seed aggregation.** The method for combining across seeds is unspecified.
- **Readout choice.** The choice (state only or state plus current observation) is deferred to M2, but M1 must pick budget levels that bracket R_term.
- **Full-history reference.** It differs architecturally from the compact model; a high-B compact point would give an in-architecture reference.

## Questions M1 is meant to answer (correctly deferred)

- Whether predictability can vary independently of quantity (see item 3).
- Tractability of enumeration and of the sequential bounds; the support must factorise across separable distractors, because naive products explode.
- Whether capacity can be made to bind: gate 6, the project's real stop condition.
- Bank informativeness.
- Per-feature observation measurability (see item 1).
- RGB distinguishability.

## Assessment against the review questions

- **Scientific coherence:** sound. Scope claims are honest, prior art is credited, and the failure taxonomy and oracle design are strong.
- **Mathematical correctness of E01:** correct apart from item 1.
  - The exact posterior includes the script-consistency factor.
  - EVM ≥ 0 holds only in expectation, and tie rules do not change V.
  - The lower bound L_t is a valid lower bound and the upper bound U_t a valid equivalence.
  - The sequential-memory caveats are correctly stated.
- **Prior-art accuracy:** consistent with the abstracts; full-text characterisations not verified by this reviewer.
- **Feasibility of M1:** CPU-only with a tractable cost profile. The main risk is gate 6, which the protocol handles with a stop rule.
- **Proposal completeness:** good. It lacks effort or timeline estimates and a fallback if gate 6 fails ("stop" is the only plan).
- **Publication and continuity:** the gate, incremental-writing policy and approval rules are well established.
  - Continuity relies partly on private notes and ChatGPT correspondence that are not in the repository.
  - Rounds 1–8 are undated.
  - A short status or next-action file would help.

## Limitations

Read-only review. No full texts read and no E01 code run. Round 6 verified by independent recomputation and arXiv metadata by abstract. Owner approval is still required before implementation.
