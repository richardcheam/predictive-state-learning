# Research decision log

Reconstructed from preliminary research discussions; not an exhaustive systematic review or experiment ledger. Dates of individual rounds are not established here.

| Round | Decision / finding | Consequence |
|---|---|---|
| 1 | Candidate landscape: predictive abstraction, object permanence, selective memory, causal representations, compositional dynamics, cross-world transfer, latent actions, uncertainty, multisensory learning, planning-aware representations, continual modelling and temporal abstraction. | Shortlist actionability, memory and transfer; no architecture chosen. |
| 2 | Distinguish predictable, controllable and task-relevant information; distinguish information availability, encoding and downstream usage. | Reject generic action-alignment or appearance invariance as a novelty claim. |
| 3 | Study persistent states and bounded memory; earlier continuous-intelligence notes inform the long-term vision. | Memory is a serious contender; generic memory-augmented JEPA and action-conditioned retrieval insufficient. |
| 4 | Distinguish transfer of perception, actions, dynamics, mechanisms and function; latent coordinate ambiguity matters. | Transfer retained as later validation; generic shared latent actions not enough. |
| 4.5 | Streaming interaction literature (MIRAGE, JoyAI, Thinking Machines, VL-JEPA) connects continuous perception, response timing, memory and selective decoding. | Streaming assistance is a possible application; not a mandate to train a VLM. |
| 5 | Formulate A: actionability under held-out objectives; B: bounded memory before goals are known; C: selective invariance under changing dynamics. | A/B converge on predictive sufficiency; C deferred. |
| 6 | Finite information budget and query-frequency mismatch; reported binary enumeration suggested uniform query weighting can solve the toy failure. | Reweighting mandatory baseline; original diagnostic code/results must be independently reconstructed before relying on them. |
| 7 | Recoverability and joint information value are established concepts; reported subset-selection diagnostic suggested a cost-aware heuristic nearly matches restricted oracle on synthetic tasks. | Reject generic cache/retention scoring as flagship; focus on learning representations. Original code/results not in repository; reproduce before citing quantitatively. |
| 8 | Select persistent actionable predictive state learning provisionally; choose MiniGrid subject to M1 validation. | E01 approved for environment implementation only; novelty and architecture unresolved. |
| 9 (2026-12-09) | Independent methodology review of PR #1; owner adjudication with ChatGPT accepted the verdict "approve M1 with required revisions" and corrected several recommendations. | E01 protocol v0.2. See dated entry below. |

## Rejected standalone proposals
Simple hidden physical property estimation; generic vision–tactile alignment; generic compact/hierarchical JEPA; appearance/dynamics factorisation alone; generic physical-state supervision; generic decision-aware or invariant JEPA; generic information bottleneck; query-frequency reweighting as an invention; recovery-cost memory selection; full streaming assistant or complete world-model reproduction as the main contribution.

Rejection is of a novelty claim, not of a method as a baseline or useful component.

## Current decision (as of round 8)
Persistent predictive states under partial observability and changing objectives are the research focus. Actionability is the main evaluation outcome. Multimodality, recoverability, temporal abstraction and transfer remain potential extensions. No specific new method is approved.

## Open issues (as of round 8)
Validate memory-dependence, observability and intervention coverage. Specify objective-family split, metric, oracle definition, architecture parity, compute measurement and confirmatory thresholds. Recheck closest recent literature and recreate earlier toy diagnostics if used. No results of E01 exist yet.

## 2026-12-09 — Round 9: independent review and protocol v0.2

Earlier entries above are kept as recorded; this entry amends them, it does not replace them.

**Review.** Independent methodology review of PR #1 at commit `3e0b37d`, recorded unchanged in `research/reviews/2026-12-09_pr1_e01_review.md` (commit `ba759c8`). Verdict: approve M1 with required revisions.

**Adjudication.** The owner reviewed the findings with ChatGPT and accepted C1–C3, M1–M8 and the relevant minor findings, with corrections. The disposition of each finding is in `research/reviews/2026-12-09_pr1_review_disposition.md`.

**Corrections to the review's recommendations** (summary):
- Claim types are separated: objectives withheld during pretraining, compositional utilities over known outcome features, and transfer to new outcome features with limited probe supervision are in scope; genuine zero-shot objective generalisation is not.
- Non-additive utilities need joint outcome predictions.
- Oracles are defined separately; exact posteriors must include information carried by actions and their consequences.
- Expected value of memory is non-negative only in expectation; realised per-instance differences can be negative.
- Instance properties are recorded as separate attributes, not mutually exclusive strata.
- Action-only probes are compared against a policy-specific baseline, not chance.
- Exact oracle checks validate the instrument and are not evidence of representation failure.
- Additional neural baselines belong to M2, not M1.
- Round 7 reconstruction is not a blocker.

**Decisions.**
- E01 is scoped to delayed objectives and within-episode memory. Cross-episode persistence and continual learning are not claimed. The project title and long-term direction are unchanged.
- v0.1 hypotheses H1–H3 are retired, not erased (text preserved in protocol §11), and replaced by measurable H1 (regret gap against a learned full-history reference), H2 (distractor predictability and capacity), H3 (resistance to known fixes) and a conditional H4.
- The generic finding that predictive models can lose useful information is prior art and not a contribution.
- M1 is CPU-first instrument validation with no neural training, using a finite hidden-factor generator and a finite library of observation-independent exploration scripts for exact inference.
- CALI, LATER, CLWM, Jeen et al. 2025 and Ni et al. 2024 require full-text comparison before M2 approval.
- The Round 6 diagnostic is in M1 scope if a specification can be written for the public record; otherwise it is dropped with a recorded reason.

**Machine-specific findings to verify before M2** (not M1 blockers): on the Linux machine with the Pascal-generation 4 GB GPU, the GPU driver could not be queried during the review (driver/library version mismatch), and PyTorch was not installed. PyTorch's CUDA 12.8+ builds do not support Pascal GPUs, and published wheels drop Pascal entirely from release 2.15; a compatible version must be pinned or CPU used. No drivers or dependencies were changed.

**Updated milestone gates.** M1 gate: protocol §10. M2 entry: M1 gate passed and reviewed; H1–H3 thresholds reviewed against development evidence; mandatory full-text comparisons done; baselines B5, B7–B9 specified with supervision table; hardware verified.

## Open issues (2026-12-09)
- Whether a MiniGrid generator can vary distractor predictability independently of quantity, keep exact enumeration tractable, and make capacity bind (M1 questions).
- Whether a specification of the Round 6 diagnostic can be written for the public record.
- Choice of Δ_min, sample sizes and seeds after development evidence.
- Full-text comparison with the five mandatory references; code availability.
- Compatibility of a memory-augmented forward–backward baseline with E01.
- Whether 56×56 RGB keeps every hidden attribute distinguishable.
- Comparison with POPGym, Memory Gym and Memory Maze semantics; the unidentified Thinking Machines reference.
