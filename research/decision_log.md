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

## Rejected standalone proposals
Simple hidden physical property estimation; generic vision–tactile alignment; generic compact/hierarchical JEPA; appearance/dynamics factorisation alone; generic physical-state supervision; generic decision-aware or invariant JEPA; generic information bottleneck; query-frequency reweighting as an invention; recovery-cost memory selection; full streaming assistant or complete world-model reproduction as the main contribution.

Rejection is of a novelty claim, not of a method as a baseline or useful component.

## Current decision
Persistent predictive states under partial observability and changing objectives are the research focus. Actionability is the main evaluation outcome. Multimodality, recoverability, temporal abstraction and transfer remain potential extensions. No specific new method is approved.

## Open issues
Validate memory-dependence, observability and intervention coverage. Specify objective-family split, metric, oracle definition, architecture parity, compute measurement and confirmatory thresholds. Recheck closest recent literature and recreate earlier toy diagnostics if used. No results of E01 exist yet.
