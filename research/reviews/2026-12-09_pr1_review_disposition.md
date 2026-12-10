# Disposition of the independent review of PR #1

- Date: 2026-12-09
- Review: `research/reviews/2026-12-09_pr1_e01_review.md` (commit `ba759c8`), kept unchanged as a historical record.
- Adjudication: by the owner, with ChatGPT as a second reviewer. This record summarises decisions; it does not reproduce private correspondence.
- Outcome: verdict **APPROVE M1 WITH REQUIRED REVISIONS** accepted. Implemented in E01 protocol v0.2, charter, decision log round 9 and literature register.

## Finding dispositions

| Finding | Disposition | Where implemented | Modification to the review's recommendation |
|---|---|---|---|
| C1 Held-out objectives recombine supervised outcome labels | Accepted, modified | Protocol §1 | Claims split into four types; E01 covers T1–T3. No readout is required to predict outcome semantics without a stated way to learn them. Non-additive utilities need joint outcome predictions. |
| C2 Hypotheses not falsifiable; general form is prior art | Accepted | Protocol §7, §11 | H1–H3 rewritten with rejection conditions; v0.1 text preserved. |
| C3 Visibility instead of identifiability; oracles undefined | Accepted, modified | Protocol §3 | Five oracles defined separately. The review's per-instance "value of memory" is replaced by expected value of memory (non-negative only in expectation; realised differences can be negative). Identifiability, decision dependence and bank informativeness are separate attributes, not mutually exclusive strata. Exact checks validate the instrument only. |
| M1 Capacity never scarce | Accepted, extended | Protocol §2, §4 | Distractor predictability added as a factor independent of quantity, where feasible. Lossless, task-sufficient and predictive information requirements distinguished. Budget counts all persistent state. M1 only establishes whether competition can be created. |
| M2 Discarded vs. encoded-but-unusable not separable | Accepted | Protocol §8 | Probes, controls, random encoder and fact-oracle readout placed in M2, not M1. |
| M3 Coverage and action-history leakage | Accepted, corrected | Protocol §5 | The review's requirement that action-only probes sit at chance is **withdrawn**: observation-conditioned actions legitimately carry history information. Leakage is tested against a policy-specific baseline. Privileged exploration prohibited. |
| M4 Candidate bank | Accepted | Protocol §5 | K, H, ties, support and reporting specified (provisional values). |
| M5 Statistics | Accepted, modified | Protocol §9 | Minimum meaningful effect separated from power calculation; equivalence testing required for "gap closed"; no claim of reliable hierarchical uncertainty from 3–5 seeds. |
| M6 Baselines | Accepted | Protocol §8 | Supervision table; forward–backward baseline or documented incompatibility. |
| M7 Prior art | Accepted | Literature register | Five mandatory full-text comparisons before M2. No research gap claimed. |
| M8 Round 6 negative evidence | Accepted, modified | Protocol §12 | Round 6 in M1 scope or dropped with reason; Round 7 not a blocker. |
| m1 Scope wording | Accepted | Charter, protocol §1 | Within-episode memory and delayed objectives only. |
| m2 Oracle naming | Accepted | Protocol §3 | |
| m3 MiniGrid details | Accepted | Protocol §2, §5, §6 | |
| m4 Traceability | Partly addressed | Decision log, register | Earlier rounds remain undated; no source exists to date them. |
| m5 Hardware | Accepted, modified | Decision log round 9 | Recorded as machine-specific items to verify before M2; M1 is CPU-first; nothing installed or changed. |

## Points where the implementation goes beyond or differs from the adjudication instructions

1. **Finite exploration-script library for evaluation instances.** An exact current-observation posterior needs a sum over all histories that end in the current observation, which is tractable only for a finite, enumerable exploration policy class. Protocol §3 therefore requires a finite library of observation-independent scripts for exact-oracle evaluation instances. Observation-only reactive policies remain allowed for training data.
2. **Absolute direction excluded** from encoder input by default (MiniGrid's dict observation includes it; an egocentric agent has no compass). This is a design choice and can be reversed with a recorded reason.
3. **Round 6 reconstruction depends on the owner.** Its specification lives in private notes that are not in this repository. It can be rebuilt only if a specification suitable for the public record is written; otherwise it is dropped with that reason.
4. **H2 causal wording.** Effects of the manipulated factors (distractor predictability, capacity) are causal within the environment; the link between fact decodability and regret across trained models is correlational and is reported as such.
5. **Machine details in the original review.** The original review, which is kept unchanged by instruction, includes a GPU driver library version and memory usage for one machine. New documents use only the GPU generation and the compatibility issue. The owner may decide whether that detail in the historical record is acceptable.

## Unresolved issues and remaining blockers

Blockers for starting M1 implementation:
- Owner acceptance of protocol v0.2.

Open questions to be answered by M1 itself:
- Whether distractor predictability can be varied independently of quantity in MiniGrid.
- Whether exact enumeration stays tractable at useful evidence loads.
- Whether capacity levels can be made to bind.
- Whether a Round 6 specification can be published.

Blockers for M2 entry:
- M1 gate passed and independently reviewed.
- Full-text comparison with CALI, LATER, CLWM, Jeen et al. 2025 and Ni et al. 2024.
- Thresholds reviewed against development evidence.
- Hardware verified.

## Second adjudication (protocol v0.2 → v0.2.1)

The owner reviewed v0.2 and this disposition (commit `47d1592`) with ChatGPT and approved the research foundation subject to focused corrections, implemented in protocol v0.2.1:

| Issue raised | Disposition | Where |
|---|---|---|
| Stochastic distractors were inconsistent with deterministic posterior enumeration | Accepted: deterministic sequences by default; stochastic distractors only with exact forward filtering validated against explicit enumeration; assumptions stated | Protocol §2, §3 |
| Decision-class count and entropy were presented too strongly as memory requirements | Accepted: terminal decision classes (current observation as side information) separated from a sequential-memory count; neither is a general bound on learned recurrent memory | Protocol §4 |
| n-gram coverage presented as support | Accepted: proxy only; state-conditioned and outcome-transition diagnostics added | Protocol §5 |
| Worst-case variance 0.25 was wrong for paired differences | Accepted: corrected to 1 (≈2,500 independent instances at Δ_min = 0.05 as an upper planning figure) | Protocol §9, §10 |
| Candidate bank too rigid | Accepted: development comparison of random and structured goal-independent banks; final bank independent of hidden state and future objective; informativeness reported | Protocol §5 |

Earlier points 1, 2 and 4 in "Points where the implementation goes beyond or differs" were confirmed. Point 3 (Round 6 depends on the owner) is resolved: a specification is now recorded (`research/experiments/E01/round6_diagnostic_spec.md`), with expected values independently recomputed with exact arithmetic. Point 5 (machine details in the original review) remains for the owner.

The review's own worst-case variance figure was not the error corrected here; the 0.25 figure was introduced in protocol v0.2 and is corrected in v0.2.1.

Remaining pre-implementation blocker for M1: owner authorisation only. M2 entry requirements are unchanged.

## Final preparation (protocol v0.2.1 → v0.2.2)

After review of commit `5fcd868`, the owner asked for the five full-text comparisons, a standalone proposal and verification of two protocol points. Outcomes are recorded in the decision log (round 12) and literature register. Two corrections concern errors in v0.2.1 text: the exact posterior did not check that each configuration's own script produces the observed actions, and the sequential-memory count was presented as an exact minimum although only bounds are justified on a finite support. Both are corrected in protocol v0.2.2. The original review is unchanged.

