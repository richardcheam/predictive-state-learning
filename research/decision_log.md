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
| 10 (2026-12-09) | Second adjudication of protocol v0.2: research foundation approved subject to focused technical corrections; Round 6 diagnostic reconstructed by the second reviewer. | E01 protocol v0.2.1 and Round 6 specification. See dated entry below. |
| 11 (2026-12-09) | Owner sets peer-reviewed publication as an explicit long-term objective and a cumulative trajectory from predictive representation learning to continuous autonomous intelligence. | Publication-readiness gate added to the charter; consolidated proposal created. See dated entry below. |
| 12 (2026-12-09) | Final preparation of the proposal: full-text comparison of the five mandatory references; final technical verification of the protocol. | Protocol v0.2.2; literature register at full-text level for five entries; proposal expanded into a standalone draft. See dated entry below. |
| 13 (2026-12-10) | Final pre-approval review adjudicated: READY WITH MINOR CORRECTIONS. | Protocol v0.2.3; proposal amended; next-action record created. See dated entry below. |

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

## 2026-12-09 — Round 10: second adjudication and protocol v0.2.1

Round 9 and earlier entries are unchanged.

**Adjudication.** The owner reviewed protocol v0.2 and the review disposition (commit `47d1592`) with ChatGPT. Verdict: approve the research foundation, subject to focused technical corrections. The research direction is not reopened and no further broad literature review is planned.

**Corrections adopted in protocol v0.2.1:**
- Deterministic distractor sequences by default; stochastic distractors only with an exact, validated inference rule, with prior and inference assumptions stated.
- Information requirements split into lossless storage, terminal decision classes (with the current observation as side information), sequential memory for a step-by-step update, and predictive classes. None is described as a general exact lower bound on recurrent memory.
- Action n-gram coverage is a preliminary proxy only; state- or observation-conditioned diagnostics added.
- The worst-case variance of paired utility differences in [−1, 1] is 1, not 0.25; observed paired variance is used for later power calculations.
- Development comparisons of random and structured goal-independent candidate banks allowed; the final bank stays independent of hidden state and future objective; informativeness reported.

**Confirmed:** the finite exploration-script library and the exclusion of absolute direction for E01; the distinction between causal effects of manipulated factors and correlational links between fact decodability and regret; the five mandatory full-text comparisons as M2 entry requirements.

**Round 6.** The second reviewer reconstructed and executed the finite-state diagnostic and reported that it reproduced the earlier results exactly. The specification is recorded in `research/experiments/E01/round6_diagnostic_spec.md`; its expected values were independently recomputed with exact rational arithmetic during this amendment. It is a reconstruction, not recovered code; the finding is limited to the constructed problem; uniform weighting is a mandatory baseline, not a contribution. Implementation and regression tests are M1 work. The round 9 open issue about publishing a Round 6 specification is resolved.

**Pre-implementation blockers for M1:** none beyond owner authorisation of implementation. Questions M1 is intended to answer are listed in protocol §2–§5 and §10.

## 2026-12-09 — Round 11: publication objective and consolidated proposal

Earlier entries are unchanged.

**Decision (owner).** Peer-reviewed scientific publication is an explicit long-term objective. The programme should develop as a cumulative trajectory connecting predictive representation learning, persistent predictive states, multimodal learning, latent reasoning and continuous autonomous intelligence. At each substantive scientific milestone, assess whether the findings form an independently publishable contribution.

**Recorded in:**
- Charter: long-term trajectory, publication section and milestone P (publication-readiness assessment).
- `research/proposal.md` (new): consolidated Final Research Proposal and Project Plan, drafted from existing records plus the publication strategy. No such document existed in the repository before; it is pending owner approval, and the existing records govern where they differ.

**Constraints.** Publish only substantive, defensible contributions; no publication for engineering milestones alone; no artificial fragmentation; no unsupported novelty claims. Peer-reviewed archival publications are distinguished from preprints, technical reports and non-archival workshop submissions. Venue policies (archival status, preprints, dual submission, AI use) are checked at selection time. Any submission, including preprints and workshops, needs explicit owner approval.

**Follow-up decisions (owner, same day).**
- Owner approval is required for every public manuscript release: preprints, workshop papers, conference papers and journals.
- Venue policies and submission requirements are checked when a contribution approaches publication readiness; no venue or deadline is selected now.
- Incremental scientific writing: publication-quality material (verified references, formulations, hypotheses, methods, versioned results, negative findings) is maintained alongside the research; the complete record is kept separate from concise LaTeX manuscripts, created only when justified; no speculative manuscripts for long-term stages.
- `research/proposal.md` is the single authoritative draft of the consolidated proposal and project plan, to become standalone over time; ChatGPT will review it independently before the owner sees a final version.
- The GPU driver detail in the original review stays as part of the historical record (disposition point 5 resolved).

**Not authorised by this amendment:** implementation, model training, manuscript submission, merging PR #1, or approval of the proposal itself.

## 2026-12-09 — Round 12: full-text prior-art comparison and final technical verification

Earlier entries are unchanged.

**Request (owner, after ChatGPT review of `5fcd868`).** The research foundation is substantively accepted as a draft. Complete the five mandatory full-text comparisons, expand `research/proposal.md` into a standalone proposal, and verify two technical points in the protocol. No implementation.

**Full-text comparisons** (details and check levels in the literature register). All five papers were accessible and read in full (Ni et al.: main paper; appendix proofs not checked). Code was inspected only for Jeen et al. (not run); CALI, CLWM and LATER link no code; Ni et al.'s code was not inspected.
- Already established and therefore not claimable: predictable distractors displacing control information in compact JEPA latents (CALI); decodable states that misrank candidate plans (CALI); counterfactual collapse under partial observability and outcome-based separability audits (CLWM); matched-history interventions, the retention–readout distinction and memory overwriting (LATER); memory helping reward-free pretraining under partial observability (Jeen et al.); the theory linking observation-, self- and value-predictive history representations (Ni et al.).
- Not reported by these works: the combination E01 targets (objective-withheld pretraining, delayed evidence, exact oracles, quantized budget, predictability varied independently of quantity). This is not taken as evidence of novelty.
- Consequences for E01: latent-change inverse dynamics added as H3 control (g); evidence-age attribute added; the forward–backward baseline is noted as producing closed-loop policy values, not values of open-loop candidates (its form is an M2 decision); label-using methods such as CLWM are compared only against baselines given the same labels.

**Technical verification (protocol v0.2.2).**
- *Exact posterior.* The v0.2.1 rule required that replaying the observed actions in a configuration reproduces the observations. That is insufficient: a configuration whose own script would have acted differently must be excluded. Corrected to require both that the configuration's script produces the observed actions and that it then produces the observed observations; the current-observation posterior is stated directly.
- *Sequential memory.* The v0.2.1 text (drafted by Claude) called the prefix-class count "the minimum" memory. On a finite support, the agreement relation between prefixes is not transitive, and exact minimisation of incompletely specified state machines is NP-hard in general (Pfleeger 1973, checked via citing works). Replaced by a lower bound (pairwise-incompatible prefixes) and an upper bound (a valid equivalence), exact only when they coincide, and valid only for time-indexed deterministic machines with exact decisions.
- Terminal decision classes are given with and without the current observation as readout side information, and the relation R_term⁰ ≤ R_pred is stated with its condition (outcomes are functions of future observations).
- Status line: M1 implementation needs explicit owner authorisation; acceptance as a draft does not give it.

**Proposal.** Expanded to a standalone draft (motivation, examples, related work and positioning, mathematical foundations, hypotheses, E01 design, infrastructure vs. contribution, trajectory, potential contributions, publication strategy, feasibility, risks and rejection criteria, governance, open questions). Publication policies preserved verbatim; no venue, deadline or number of papers selected.

**Unresolved, to be answered by M1:** tractability and informativeness of exact enumeration and the sequential-memory bounds; whether predictability can vary independently of quantity; whether capacity binds; candidate-bank informativeness; whether each outcome feature is a function of future observations; RGB distinguishability.

**Unresolved, for later:** readout design (state only or state plus current observation); form and cost of the forward–backward baseline; thresholds and sample sizes; Ni et al.'s appendix proofs and code audits not done.

**Not authorised by this amendment:** M1 implementation, model training, manuscript submission, merging PR #1, or approval of the proposal.

## 2026-12-10 — Round 13: final pre-approval review and protocol v0.2.3

Earlier entries are unchanged.

**Review.** A fresh independent reviewer (Claude Sonnet 5.5 in Claude Code, consulting an Opus 5.5 advisor) reviewed commit `b727a1c` read-only. Recorded in `research/reviews/2026-12-10_final_preapproval_review.md`. Verdict: READY WITH MINOR CORRECTIONS. Round 6 expected values were independently recomputed and matched exactly. The arXiv abstracts of the five compared papers were checked; full texts were not re-read.

**Adjudication (owner, with ChatGPT).** Verdict accepted. The research direction, overall programme and M1 methodology are substantively accepted for final proposal preparation. Implementation is not approved. Disposition in `research/reviews/2026-12-10_final_review_disposition.md`.

**Corrections adopted (protocol v0.2.3 and proposal):**
- *Predictive and decision sufficiency.*
  - Predictive equivalence implies decision equivalence only if each outcome is, per candidate, a common function of that candidate's future observations, or a feature set has an identical conditional joint distribution within each predictive class.
  - Dependence on arbitrary history is not sufficient.
  - Conclusions about approximation-induced decision insufficiency are conditional on this.
  - H1–H3 use observation-measurable outcomes; other outcomes are a separately reported diagnostic with an exact predictive-insufficiency loss.
- *Statistics.*
  - Minimum meaningful effect, detection criterion, practical significance criterion, equivalence margin and planning effect are distinguished.
  - Power is computed for the complete acceptance rule: about 50% at Δ_min whatever the sample size; about 619 instances at δ_plan = 0.10; about 3,426 for an equivalence conclusion. All three figures assume worst-case variance and ignore clustering.
  - Normalized regret is defined.
  - Exactly one primary H1 cell is locked before confirmatory evaluation.
  - An ordered decision table covers supported, rejected, reversed and inconclusive results.
- *Distractor information demand.*
  - Quantity, predictability, predictive information demand D_dist (excess predictive classes over a matched distractor-free support) and capacity are distinguished.
  - Library-entry entropy is not equated with necessary predictive memory.
  - H2 tests the interaction between demand and binding capacity, without assuming the gap vanishes at non-binding capacity.
  - Gate 6 is rewritten around D_dist and constructive capacity witnesses.
- *M2 requirements recorded, not implemented:*
  - constructive capacity evidence;
  - B10, a high-capacity architecture-matched control;
  - B11, a budget-matched privileged-supervision diagnostic;
  - a definition of balanced weighting;
  - fair tuning budgets;
  - full-text review of LRC-JEPA and MEMAUDIT;
  - seed aggregation;
  - the readout interface.
  Theoretical state-machine capacity is distinguished from learned capacity.
- *Proposal.*
  - Provisional, uncalibrated effort estimates, separating executable commitments (M1, on authorisation) from conditional ambitions.
  - A bounded fallback if information competition cannot be established: diagnose, at most one simplification or alternative environment, then stop for owner review.
  - The five-stage trajectory, publication strategy and incremental writing policy are unchanged.
- *Continuity.* `research/NEXT.md` records the current state, authorisations and next action so that a fresh agent can resume from the repository.

**Not authorised by this amendment:** M1 implementation, model training, merging PR #1, or publication or submission. PR #1 stays in draft.

**Next action:** ChatGPT prepares the consolidated research proposal for the owner's personal assessment and explicit approval.

## 2026-12-10 — Round 14: owner approval and start of M1

Earlier entries are unchanged.

**Decision (owner).** The consolidated research proposal and E01 protocol v0.2.3 are approved. PR #1 is merged (approved foundation `72313a664135dc66022551c5bbe8654de1bb8555`, merge commit `027b67058a635edd88f67ef4dbcbb5604aaeaa4e`). CPU-only M1 implementation is authorised on branch `research/m1-instrument`, to proceed autonomously through routine implementation decisions and to stop at the completed M1 gate with evidence for independent review.

**Authorised:** M1 under protocol v0.2.3, including the bounded fallback if information competition cannot be established.

**Not authorised:** neural model training, M2, new learning mechanisms, paid compute, manuscript submission, and merging the M1 pull request.

**Stop conditions:** the fallback fails; the resource budget is exceeded; a substantive scientific scope change becomes necessary.

## 2026-12-10 — Round 15: M1 executed and gates evaluated

**Outcome.** Eight gates pass, gate 7 (sample adequacy) is inconclusive, none failed. The bounded fallback was not invoked. Evidence: `research/experiments/E01/m1/report.md`.

**Implementation decisions taken within the authorisation (all recorded for review).**
- Positive control is an in-generator hidden-key family with a visible-key twin (EVM exactly 0), not stock MemoryEnv, which has no hidden-factor generator for exact oracles.
- Candidate bank is the enumerated grammar (K = 218), not the provisional K = 64: a random 64-sample finds no informative candidate (informative fraction 0 vs 0.69).
- Distractors are an observation overlay on far-row cells asserted never visible; independence from the relevant world is verified by a brute-force product audit.
- Sequential memory: besides the protocol equivalence bound (loose, about 3 bits), a constructive backward machine gives an exact witness; the lower bound is a greedy clique.
- Predictability (mean conditional entropy) equals H(S_0..S_T)/(T+1) for deterministic streams, so it is independent of predictive demand; D_dist is the operative variable.

**Open items for the owner before M2.** Enlarge the relevant support or accept exploratory status (gate 7); fix the readout interface (state-only vs plus o_T) because it changes D_dist; hardware and 56x56 RGB distinguishability checks.

**Not authorised and not done:** neural training, M2, paid compute, submission, merging the M1 PR.

## 2026-12-10 — Round 16: M1 completion amendment (owner decisions after review of PR #2)

**Owner decisions recorded.** Accept the custom hidden-key positive control and the structured K = 218 bank; accept the tighter constructive sequential bound subject to verification; **state-only readout is the primary M2 interface**; enlarge the relevant support before confirmatory neural experiments.

**Repository hygiene.** PR #2 (`research/m1-instrument`, head `36f92f7`) tracks about 7,000 `.venv/` files: commit `36ccc8c` was made with `git add -A` before `.gitignore` was tracked. Nothing was rewritten remotely. The clean history is on `research/m1-clean` (from `main`, no environments, caches or machine files); PR #2 and its branch are untouched, and closing them is the owner's decision. A tracked-file audit is in the PR description.

**Corrections.** (1) *Provenance:* the first report stamped the parent commit, not the code commit. The run now records `git rev-parse HEAD`, a clean-tree flag, the full package list and hardware, and was run from a clean tree in a fresh virtual environment built from the full pinned freeze. (2) *Runtimes:* the 22.2 s figure was fully warm and the 146 s figure was only partly cold (one cached support was kept); both were mislabelled. The cache is removed; the genuine cold run took 1061 s. (3) *B_free:* the decision-oriented equivalence bound is not a predictive bound. B_free now uses a verified constructive predictive machine (label = history-level predictive class) times verified per-stream distractor machines; the terminal count R_pred0 is the lower bound. (4) *Witness verification:* the decision witness is rebuilt and verified exact on the complete pooled support and on the brute-force product with distractors. (5) *Coverage:* reported across the whole bank for the three protocol diagnostics, with n_min sensitivity; the evaluation-set rule (declared before analysis) requires the oracle's choice and one optimal candidate to be covered locally and for outcome transitions; the 3-gram proxy is a sensitivity label (it removes every instance). (6) *Gate evaluator:* every status is now computed from explicit criteria listed in `gates.json`.

**Generator enlargement (bounded, within the accepted instrument).** Four hidden layouts (spur and arm lengths differ), a fifth exploration script, and four key colours: 1,280 relevant configurations instead of 144. Two design choices, both about coverage honesty: exploration scripts pad with the no-op toggle (also used by candidates) instead of `done`, and each key trip includes one idle step while carrying. Without them candidates padded with toggles were out of support in every layout except A, which made the enlargement not count. The bank is unchanged.

**Gate 7 rule (declared before the numbers).** Independence unit (layout, za, zb) for carry objectives; scripts, tile factors, distractor replicas and objectives are not independent. Splits are unit-disjoint by seeded hash; leave-one-layout-out is reported. The gate stays INCONCLUSIVE unless units reach the planning figure. Exact finite-population evaluation and statistical generalisation are reported separately.

**RGB.** 56x56 RGB (8 px tiles): our render path equals MiniGrid's `RGBImgPartialObsWrapper` frames; zero collisions; minimum tile difference reported including the agent cell.

**Not authorised and not done:** neural training, M2, new learning mechanisms, paid compute, merging.

## 2026-12-10 — Round 17: owner decisions on the M1 amendment, independent verification, M2 readiness

**Owner decisions.** M1 amendment conditionally accepted as instrument validation. Gate 7 INCONCLUSIVE accepted; statistical claims remain exploratory; the generator is not enlarged at this stage. Toggle padding and the idle step while carrying are accepted as documented generator design choices, **not as evidence of broad counterfactual coverage**. Retirement of PR #2 and its branch approved after checks. PR #3 is not merged; M2 is not started.

**Independent verification (fresh reviewer, read-only).** Verdict: **verified with minor corrections, no blockers**, at PR #3 head `e5056b2325caa77a5441c5e4a95f77a6507bcb0a` (results source commit `3f397beeb1a44deb6849dd82f9034dbd255b8c04`). Reproduced: 24 tests pass from the exact head in a fresh environment; regenerated `gates.json`, `report.md`, `results.md` byte-identical; a cold rerun at `3f397be` (1067.9 s, peak 222.5 MB) gave an identical `results.json` except timing, resource, branch and command fields. The two post-run `report.py` edits (gate-5 criterion tightened, one caveat sentence) change no result and relax no criterion. Minor corrections (stale README, NEXT.md round, protocol status branch name) are fixed on the M2-readiness branch.

**Unresolved risks recorded by the reviewer (weak M1 audit criteria; no result affected).** (i) Gate 1 source-state preservation audits a private copy, not the production `run_candidate`; (ii) gate 4 does not assert absence of direction, coordinates, object IDs and `info`, and its mission check cannot fail; (iii) gate 6(d) `B_free >=` clause is a tautology; (iv) gate 9 cannot realistically fail and excludes test and development CPU time; (v) the product audit covers one layout, m = 1 and does not brute-force the predictive-machine product (the reviewer's own small-case check agrees). Also: the coverage filters are non-selective on the evaluation set only because of the two documented generator choices (this was missing from round 16 and is recorded here). These are carried into the M2 readiness prerequisites (P3).

**PR #2 retirement checks.** All 39 non-`.venv` files of #2 exist on the clean branch with equal or newer content; the first-pass `results.json` is preserved in commit `732039b`; no credentials found (one false positive in a bundled font blob); #2's tracked `.venv` embeds the local username path, a further reason to retire it. #2 is closed and its branch deleted by the owner's approval.

**Prior-art update.** LRC-JEPA and MemAudit read at full-text level via arXiv HTML (appendices partly summarised; stated in the register). Neither reports the combination E01 targets; LRC-JEPA is the closest on persistent-predictable-nuisance competition (a method with an architectural bypass, not an oracle evaluation); MemAudit contributes evaluation practice (double-certified oracles, extraction-versus-selection bounds, cost-model sensitivity). Not evidence of novelty.

**M2 readiness.** `research/m2_readiness.md`: verdict not ready to start M2; a bounded development-only pilot is proposed for approval, with provisional definitions of balanced weighting, tuning budgets, representation-versus-counterfactual diagnostics, B10 and B11, quantised capacity enforcement, leakage prevention, an encoder-distinguishability gate, an uncalibrated hardware estimate that must be profiled first, and a power reassessment (56 independent units give a minimum detectable effect of about 0.19 at worst-case variance). Nothing is authorised by it.

**Not authorised and not done:** merging PR #3, M2, neural training, a novel architecture or loss, generator changes, held-out access, paid compute.

## 2026-12-10 — Round 17 (continued): M1 audit hardening, E0 encoder check, hardware profile

**M1 hardening (no scientific change).** Gate 1 now audits the production `run_candidate` with a full source-state fingerprint; gate 4 enforces one observation function (shape, alphabet, mission/step invariance, hidden-state independence, 180-degree rotation invariance); gate 6 recomputes B_bind/B_free in integers from per-time state counts and requires the constructed predictive product machine to be exact; gate 9 uses a measured ledger (`e01/account.py`) with wall and CPU separated and prior development time included as a documented estimate (6,982 CPU-seconds, unmeasured). The product audit covers three layout/m cases (A m=1, B m=2, C m=3), all exact. Negative regression tests (`tests/test_hardened_gates.py`) show each hardened gate fails on a deliberate violation. Code `751711d`; two stale unit tests updated at `c56954d` (found when the first test run, kept as `pytest_first_attempt_2_stale_tests.txt`, failed 2 of 55). Cold run from the clean `751711d` in a fresh venv with the frozen requirements: 1,103 s, regenerated results identical to the verified `e5056b2` results except `meta.commit`, resource timings and the new audit fields (58 new keys, 11 retired leakage-schema keys). Gates 1 to 6, 8, 9 PASS, gate 7 INCONCLUSIVE. Artifacts `4eeee69`; the previously verified head is recoverable as tag `m1-verified-e5056b2`.

**E0 (authorised neural work, development units only).** Held-out manifest sealed and hashed (`bf2ce87`) before any neural code. Small CNN encoder (464,886 parameters), 3 seeds, sizes 128 to 4,096. Distractor symbols learnable from 512 frames; key colours (agent and front cell) reach 1.00 at 2,048 frames and are at or below chance up to 1,024 under the fixed recipe; floor colour 0.97 to 0.995 and not monotone. Masked-cell control at chance; minimal colour edits followed (1.00 keys, 0.98 to 1.00 floor). **Not established:** off-target invariance (the test selected zero frames; a test defect) and the cell-swap composite test fails for the object targets (out-of-distribution composites; not interpreted as a shortcut, not dismissed). No symbolic substitution, no resolution increase; a controlled repair is proposed, not run.

**Hardware.** Apple M1, 8 GB: encoder plus GRU core with finite scalar quantisation, batch 32 x T = 30: 58 to 67 sequences/s on CPU (0.49 s per step at 10 bits), 405 sequences/s on the local Metal GPU; peak memory 557 to 651 MB. Resources spent on E0: 3,874 s wall, 8,345 CPU-seconds (2.32 CPU-hours), no paid compute.

**Readiness document corrected.** Power: the previous standard deviation 0.5 was wrong; with worst-case paired variance 1 the minimum detectable difference is 0.33 for 56 units and 0.75 for about 11 held-out units (0.31 for 64). Also: offline-only code oracle with a stated distribution, leakage/invariance/sensitivity diagnostics separated, inverse-entropy weighting demoted to an exploratory baseline with a dominance audit and loss normalisation, coverage-stratified errors flagged as non-causal with confounds and matched comparisons, quantisation capacity split into theoretical, empirical and effective with enforcement details, the 252-run pilot replaced by staged feasibility, budget policy, and the prior-art limitation.

**Not authorised and not done:** the full M2 pilot, confirmatory evaluation, held-out model results, a novel architecture or learning mechanism, generator expansion, merging.

**Independent verification of the amended M1 head (`4eeee69`; fresh read-only reviewer, own worktree and venv): verified with minor corrections; no scientific number changed.** Confirmed: generator, bank, population and oracle code unchanged (additions only); `results.json` equals the verified one except `meta.commit`, timings and the new audit fields; gates unchanged (1 to 6, 8, 9 PASS, gate 7 INCONCLUSIVE); 31 hardened-gate tests in 28 s and the full suite 55 passed in 218 s. Residual findings, **not fixed in this round** (a fix changes gate code and needs another cold run; proposed, not done):
1. *Medium, gate 1:* the replay audit does not compare the fourth output `chg` (outcome-changing transitions) with the reset replay; corrupting `chg` passes. Fingerprint omits mission, `z`, `max_steps` (low; state is deep-copied).
2. *Medium, gate 4:* the hidden-state test varies only (za, zb), so a leak of the tile-colour factors passes; the step-count probe adds exactly 17, so a `step_count % 17` leak passes (contrived); rotation test uses one z.
3. *Medium, gate 9:* the verification row records the exit code of `tee`, not pytest, so a failing suite shows exit 0 (the first attempt, 2 failed, is the proof); gate 9 does not check the verification row's commit. Needs `pipefail`.
4. *Medium, honesty:* the cold run is at `751711d` but the passing test run (55) is at `c56954d` (tests-only difference); `report.md`/`results.md` say tests passed at `751711d`. Correct reading: production `751711d`, verification `c56954d`, first test attempt at `751711d` failed 2 of 55 stale tests.
5. *Medium, product audits:* in cases B and C the product structure appears only in the last one or two time steps (distractor class counts are 1 before t = 28), the m streams share one library, libraries have 2 to 3 classes while the capacity table uses a 9-class library never brute-forced, and o_T multiplication at m = 3 is not exercised. "Valid for m up to 3" is supported only for these small libraries.
6. *Low:* gate 6 integer recomputation cross-checks the formula, not an independent estimate (a mutually consistent tamper of sizes and bounds passes); the prior-development estimate excludes the hardening-round runs; ledger commands contain a scratchpad path; the per-audit RSS in the budget table is the process maximum; the privileged-fields criterion restates a MiniGrid property.
Reviewer did not check: a bit-for-bit cold regeneration, figures, the oracle math, protocol documents, E0/torch code, the M2 branch, the Round 6 values.

## 2026-12-10 — Round 18: close M1, E0 repair, conditional Stage 1

**M1 closed.** The five reviewer findings were corrected without touching the generator, bank or population: gate 1 compares `chg` through the production path and fingerprints mission, `max_steps`, `z` and attribute names; gate 4 varies the tile-colour factors (masking floor cells only), uses step shifts 1, 2, 3, 5, 17 and three rotation worlds; gate 9 records the test process's own exit status (`e01.account --output`, no pipeline) and requires the verification row to carry an output file, a clean tree and the production commit; provenance distinguishes source, test and artifact commits; product-audit claims are narrowed with a scope table. Negative tests: 37 in `tests/test_hardened_gates.py`. Final cold run from clean `f8af68c`: 1,165 s wall, 1,141 CPU s, 220 MB; full suite 61 passed at the same commit; scientific values identical to `751711d` and `e5056b2`. Independent verification of `a2b9c28`: verified with minor corrections (residual limits: gate 4 does not probe the candidate phase, key colours after pickup or floor-cell colour channels; gate 1 fingerprint holds attribute names and shares helpers with production; ledger self-attested; documentation snippet and gate-1 criterion text, fixed in `4cbf7a9`). **PR #3 merged as `d0577f6`** under the owner's round-18 authorisation after marking it ready; gate 7 stays INCONCLUSIVE.

**E0 repair.** The first run saved no checkpoints, so the same recipe was re-executed with seeded initialisation, checkpoints, confusion matrices, training curves and valid-observation interventions (criteria declared in the module before running, `6fd49b1`). Findings: (1) the instrument has **four distinct carried-key images and four front-cell key images**, one per colour, identical in training and validation, so no unseen key frames exist and only 12 valid key pairs; (2) the first run's below-chance small-sample key accuracy was a metric artefact (the model predicts *none*; restricted to colour classes accuracy is chance), with training fit but no robustness to a new overlay below 2,048 frames, and sample size is confounded with training steps; (3) at 2,048 frames and above all targets reach 1.00 in all seeds; floor and distractors pass the declared S1 to S3, keys pass every check that can be run but S1 (20 pairs per class) and single-cell off-target invariance are not evaluable; (4) the original cell-swap composites are retained and fragile across implementations (first run 0.31/0.71/0.60, repair 0.98/0.99/0.82). Verdict by the declared rule: **inconclusive for keys. Stage 1 not started.** Expenditure: 5,432 s wall, 11,790 CPU-s (3.27 CPU-hours) in total for all E0 work, no paid compute. The key-versus-distractor sample-efficiency difference is an exploratory observation, not evidence for H1.

**Readiness document.** Stale P3/P4/P5 statuses updated; state-invariance accounts for tied optimal actions; sensitivity tests are restricted to objectives with disjoint optimal-action sets; the causal claim in 5F is removed; log K is described as the uniform-class chance cross-entropy with explicit handling of constant targets; train-support and validation-only code-oracle estimates are separated and pooled development diagnostics may not hide a generalisation gap. Stage 1 is declared in `experiments/E01/m2/stage1_protocol_proposal.md` and not run.

**Not authorised and not done:** Stage 1 (pending owner acceptance of the E0 result), Stage 2, balanced-weighting experiments, novel mechanisms, generator expansion, paid compute, held-out model evaluation.

## 2026-12-10 — Round 19: Stage 1 approved and run; neural feasibility not established

**Owner decisions.** M1 accepted as closed (audit limitations kept; M1 not reopened). E0 accepted as sufficient for Stage 1 despite inconclusive key-cell invariance: recorded as an explicit owner-approved limitation, not a retroactive change to the passing criteria; the original E0 verdict stands. The instrument tests memory retention and capacity, not visual generalisation. No generator change or further encoder experiments authorised.

**Stage 1 declared before execution** (`experiments/E01/m2/stage1_protocol.md`): B11 at 8 bits and B10 at 10 bits, one seed each, 3,000 optimiser steps each, held-out manifest sealed (test units never enumerated), E0 supervision separate, 90% memory-value recovery target for B11, feature-predictive labelling and counterfactual-simulator provenance of B10 targets, applicability of the M1 bound (an upper bound, not a competition claim), cap 3 CPU-hours or 1 GPU-hour. **Amendment before any reported run:** after a 30-step smoke run showed that the M1 Bayes-choice decision tuples are support-dependent (no validation tuple occurs in training), the privileged class became (layout, za if revealed, zb if revealed).

**Result.** B11 and B10 both ended with a single quantised code; B11 loss stayed at chance (ln 48), validation memory-value recovery -0.71 (target 0.90 not met), B10 beats the declared naive predictor only through calibration of a state-free predictor (0.141 versus 0.162). Capacity enforcement, leakage and CPU/MPS consistency checks pass (code-only replay 0/1,920 mismatches; max logit difference 6e-8). Diagnosis from saved checkpoints, without further training: embeddings tiny at initialisation, grown by orders of magnitude after training, recurrent pre-activations at exactly +-1, gradient norm exactly 0 at the end. Optimisation and scale failure of the first implementation; no capacity conclusion. A first run crashed in evaluation after training B11 (missing class map on the validation split); fixed, rerun; both runs are in the ledger. Expenditure 0.52 host CPU-hours (including the unledgered smoke run) and about 0.29 GPU-hours; no paid compute.

**Proposed, not authorised:** one declared stabilisation (embedding normalisation, single bounding in the quantiser, collapse-abort rule), same budgets, one seed. **Not done:** any sweep or architecture change, Stage 2, balanced weighting, held-out evaluation, generator change.

## 2026-12-10 — Round 20: controlled stabilisation of Stage 1 (failed)

**Owner decision.** Stage 1 accepted as a failed feasibility attempt, not evidence against H1 or theoretical capacity sufficiency. One stabilisation authorised: layer-normalise the frame embedding before the recurrent cell; remove the redundant tanh before quantisation; same budgets, objectives, seeds, data, step limits; the remaining Stage 1 resource budget; no sweep. Pre-run verification of gradients, frame sensitivity and the quantiser; monitoring of code diversity, embedding scale, saturation and gradient norms on a fixed panel; abort after 200 consecutive collapsed steps; B10 controls (trained constant-state head, state ablations); B11 supervision audit; separation of observed saturation from the hypothesised cause; corrected resource accounting; sealed held-out split; stop if it fails.

**What was done.** Protocol `stage1b_protocol.md` and code `e01/stage1_stab.py` committed before execution (`a438fe6`). The first pre-run verification failed one criterion I had declared (initial final-code diversity on the panel: 1 for B11) while all three owner-specified verifications passed; I recorded a **deviation from my own pre-registration** and proceeded under the training-time abort rule (`fc1b956`). The full run's first invocation crashed after both trainings because the B10 controls call lacked an argument (my bug); the B11 record was kept and B10 was re-executed alone (both runs in the ledger).

**Result.** Both models aborted at step 200: one distinct final code on the panel at steps 0, 50, 100, 150, 200. Observed: gradients healthy at step 0, vanishing (<= 0.0005, exactly 0.0 for B10) with 48% and 97% of recurrent pre-activations saturated by step 50; normalised embedding scale stable (0.7 to 0.9) while the raw embedding grew. B10 is 3.2% worse than the trained constant-state head (criterion: at least 2% better than it and than both ablations; not met). B11 memory-value recovery -0.71 (target 0.90), mutual information between code and za, zb 0.0 bits; joint-class accuracy capped at 0.2 by unseen classes (a supervision limitation separate from the failure). Capacity, replay and consistency checks pass trivially.

**Interpretation.** Saturation and vanishing gradients are observed; the cause is not established. The embedding-scale hypothesis from Stage 1 is not sufficient (the failure persists when the embedding scale is fixed by layer normalisation), and the two simultaneous changes cannot be separated. Not evidence against H1 or capacity sufficiency.

**Resources, corrected to include every smoke run, failed attempt and diagnostic:** 0.54 host CPU-hours (1,943 s) and about 0.31 local GPU-hours (1,116 s, partly estimated) against caps of 3 and 1; no paid compute; held-out manifest sealed.

**Proposed, not authorised:** a single quantiser-free control (float recurrent state, same model, budget, seed, abort rule) to separate quantiser effects from the optimisation setup; or stop the neural line. **Not done:** any further repair, architecture change, sweep, Stage 2, held-out evaluation.

## 2026-12-10 — Round 21: floating-point diagnostic (Stage 1c)

**Owner decision.** Stage 1 and 1b accepted as failed feasibility experiments, no evidence against H1. One bounded floating-point diagnostic authorised: quantiser removed from the Stage 1b update, everything else unchanged, B11 and B10 one seed each, matched checkpoints (0, 50, 200), 3,000-update limit within the remaining budget; no bit-budget description of a float state; continuous-state variation, gradient and saturation diagnostics instead of code collapse; train-fit factor probes and development validation instead of float lookup tables or partitions; B10 controls preserved; initialisation, fan-in, gate saturation and gradients investigated with existing diagnostics; B11's unseen-class problem separated from memory; a failed mandatory preflight criterion not to be overridden.

**What was done.** Protocol and code committed before execution (`61f4a0a`, `e01/stage1_float.py`). All six mandatory preflight criteria passed (including bit-identical initial weights to Stage 1b). A smoke run crashed on a numpy/torch type mismatch after the verification; fixed, rerun; both ledgered and counted. Full run: 3,000 updates each, probes at 0, 50, 200, 1,000, 2,000 and the end.

**Result.** B10: the collapse persists (state spread 0.0, saturation 1.0, gradients exactly 0.0 from update 50 until about 2,000; no gain over the trained constant-state head, mean and shuffled ablations; recovery -0.71). B11: no collapse (loss about 1.8 to 2.3 against chance 3.87; spread about 0.45; gradients non-zero) but za and zb validation probes are at or below the majority baselines, training rows are fitted, validation joint-class accuracy 0.2 equals the seen-class share, recovery -2.43 (head) and -0.82 (class-table readout value; a limit of the class-keyed readout only, not of achievable utility; wording corrected in round 22) against the 0.90 target. Layout is decoded perfectly but probably visible in a single frame (untested).

**Interpretation.** Quantisation is not necessary for B10's failure. For B11 quantisation or its interaction with optimisation is implicated in the Stage 1b collapse, but removing it does not produce generalising remembered-factor information. Observed and not explained: input pre-activation growth (about 2 to 5.5 in 50 updates) with a GRU weight bound set by hidden size and not fan-in 137; why B11 escapes saturation and B10 does not. The neural experimental design should be reconsidered rather than repaired. Not evidence for or against H1.

**Resources, every run counted:** 0.60 host CPU-hours (2,148 s; Stage 1c added 205 s) and about 0.49 local GPU-hours (partly estimated); no paid compute; held-out manifest sealed.

**Not done:** any sweep, architecture or initialisation change, new mechanism, Stage 2, generator change, held-out access. Stopped.

## 2026-12-10 — Round 22: reassess the neural experimental design (audit only)

**Owner decision.** Close Stage 1, 1b and 1c as failed feasibility experiments (all findings preserved); no further repair of the architecture. A bounded CPU-only design audit on existing development data: (1) can the instrument test compositional memory (coverage, structurally prevented problems, exact factor oracle, compositional readout, current-observation and action-only controls); (2) does B10's actual objective reward memory (exact floors for state-free, current-observation and full-history predictors with B10's targets, candidate conditioning and loss weights; key colours versus distractors; no assumed transfer of the M1 bound); (3) a proposed minimal design separating perception, retention, composition, prediction and capacity, not implemented; correct the "class-limited" terminology. No training, paid compute, generator change, held-out access or new architecture.

**Findings.** (1) The split unit is the (layout, za, zb) class, so all revealed validation rows are in unseen joint classes: structural, independent of training. Every validation colour is seen in training for the same layout; the factor oracle equals the history oracle in value (0.5409 train, 0.575 validation); a factor-wise readout fitted on training reaches the exact history value on revealed validation rows (recovery 1.0). Train-fit controls on validation: action-only 0.3125, current-observation table 0.375, history-keyed table 0.3625. (2) B10: the distractor symbol is 80% of the state-free loss and is resolved by the current frame (no memory); of the memory-requiring reward, tile colours are 96% and key colours 3.9% (0.7% of the loss); exact terminal predictive-class counts 7.57 bits (train) and 5.52 (validation) plus 1 bit (a terminal requirement, not a sequential bound; 'does not bind' withdrawn in round 23); the M1 bounds are not assumed to transfer. (3) The "class-limited ceiling" is a limit of class-keyed lookup readouts, not of achievable utility; wording corrected in readiness, NEXT and this log (the Stage 1c results file keeps its original key names).

**Proposal (not authorised).** Staged N0 perception (with a symbolic-percept control), N1 factor-wise retention, N2 composition on the existing split, N3 predictive learning only after N1 and N2 (target definition changes need separate approval), N4 capacity sweep; a wide stateless transition network over a quantised persistent code (computation width independent of memory budget), with the capacity-bypass conventions listed in `research/m2_neural_design.md`. Literature cited from memory, not re-verified in this session.

**Resources:** audit 8.2 s of host CPU (two runs, both ledgered), no GPU; cumulative 0.60 host CPU-hours and about 0.49 GPU-hours; no paid compute; held-out manifest sealed (asserted, 0 test units enumerated).

**Not done:** any training, implementation of the proposal, generator change, held-out access. Stopped.

## 2026-12-10 — Round 23: establish a functioning memory instrument (stopped at pre-run verification)

**Owner decision.** Accept the round-22 audit; retire the previous neural design; implement and run a minimal symbolic-percept memory experiment (wide stateless transition, factor-wise supervision with explicit unrevealed handling, existing split, one seed, 90% recovery on revealed validation rows, current-observation-only, action-only and unrevealed-factor controls, sealed test split, small declared CPU budget), with five corrections: (1) no simulator configuration identifier in the readout; (2) constructive witness for the budget; (3) B10 predictive-class count is a terminal requirement; (4) fixed generative prior for unrevealed oracles; (5) the clock as a declared shared interface. Predictive objective: design only. Verify literature. Stop after symbolic feasibility; no predictive training, sweep, generator change, paid compute or held-out access.

**What was done.** Code `e01/memory_symbolic.py` (CPU only) and protocol `memory_protocol.md`. Corrections 1 to 5 implemented or documented. Witness: exact time-indexed machine on all 1,040 development configurations, 56 terminal classes, 6 bits; full grid at most 7 bits; budget 8 bits. Fixed-prior oracles on revealed validation rows: history 0.5833, current observation 0.375, action-only 0.375, state-free 0.375 (memory value 0.2083; the earlier 0.4583 current-observation value was a validation-support artefact); the final percept is identical across all configurations. **Mandatory pre-run verification failed two criteria** (final-step pre-quantisation sensitivity 0.0 against 1e-3; equality of group-level and script-level determination for all training configurations, 64 cells). Diagnosis (no training): the first is a mis-specified check (identical final percept; the other 30 steps have sensitivity 0.0014 to 0.0076), the second reflects single-unit prefix groups in the sparse training support. I did **not** override the criteria (round-21 instruction) and did not train.

**Predictive objective (design only).** `m2_predictive_objective_design.md`: reference B10 kept; memory-demand normalisation, per-family isolation, a one-parameter weighting family, generator-level variants (not authorised); allocation measured by factor probes against exact per-bit theoretical curves; the 25-fold ratio is motivation, not a neural result. **Literature** verified by web search: FSQ (Mentzer et al., ICLR 2024), predictive state representations (Littman, Sutton and Singh, NIPS 2001), Collins et al. (ICLR 2017), PSRNN (Downey et al., NIPS 2017); the rest remains from memory.

**Resources:** 12 s host CPU, no GPU, no training; cumulative about 0.60 host CPU-hours and 0.49 GPU-hours; no paid compute; held-out sealed.

**Decision requested:** approve or amend the two corrected criteria (protocol), or stop. **Not done:** any training, predictive training, sweep, generator change, held-out access.

## 2026-12-10 — Round 24: symbolic memory training (executed once; failed)

**Owner decision.** Approve the two preflight amendments (informative-step one-step sensitivity; conservative revelation times verified against observable key evidence and conflict-free labels), keep the 8-bit budget, architecture, one seed, four conditions and the 0.5 CPU-hour cumulative cap; verify evaluation uses realised simulator outcomes; keep the 90% recovery target and negative controls; separate unrevealed prediction from agreement with fixed-prior decisions; report per-factor retention, code diversity, stability and compositional validation; no repair if it fails. B10 stays the reference; normalisation and isolated-family designs are exploratory only, and normalising by current-observation uncertainty is not claimed to equalise the value of remembering different factors. No generator change, predictive training, sweep, paid compute or held-out access.

**Verification before training.** Sensitivity 0.0041 over 30 informative steps (original final-step check retained as failed). Revelation: 0 conflicting labels in 18,130 identical-history groups; 0 colour-evidence violations in 1,664 cells (labels lag first appearance by at most 11 steps); counterfactual pairs (48 to 84 per script and factor) consistent. Realised utilities used for all values; the fitted selector matches the simulator on all 1,040 configurations. A smoke run (60 updates, four models) preceded the full run; both ledgered.

**Result.** One run, 3,000 updates per model, no abort. Main: recovery -1.30 (target 0.90); current-observation-only -1.35; action-only -1.22; colour-blind -0.80. Validation (revealed rows): za 0.25 (always one colour), zb 0.0, joint 0.0 in all eight units, layout 0.625; training rows za 0.30, zb 0.32 (chance 0.25). "Unrevealed" predicted on 100% of none rows and never claimed on revealed rows, but decisions on none rows agree with the fixed-prior decision on 87.5% (layout errors). Code diversity: 4 distinct final codes, 1.6 of 5.5 label bits, mutual information with za and zb on training rows 0.015 and 0.011 bits; extreme levels only; 81% saturation. Training stable (loss 1.02 to 0.46, gradients 0.02 to 0.19).

**Interpretation.** A retention failure of this training setup, visible on training rows, so not a split or generalisation artefact; not a capacity limit (1.6 of 8 bits used); cause not established (saturated extreme-level codes are observed, not shown to be causal). The instrument itself (witness 6 bits, oracle recovery 1.0, controls at or below the main model) is not shown to be at fault. Not evidence for or against H1.

**Resources:** memory experiment 359 s host CPU of the 1,800 s cap (all rows ledgered), no GPU, no paid compute; cumulative about 0.70 host CPU-hours (the memory experiment itself used 359 s) and 0.49 GPU-hours; held-out sealed.

**Not done:** any repair, further training, predictive training, sweep, generator change. Stopped.

## 2026-12-10 — Round 25: scientific reassessment (CPU only)

**Owner decision.** Close the symbolic neural experiment as a failed feasibility attempt, preserve all findings, no further neural repair or training; investigate (exact, tractability first) whether objective-induced information loss can be separated from optimisation failure on the finite-state instrument; review Round 6, arXiv:2611.03414 and 2612.15300, predictive rate-distortion and distractor literature; seek reasons to reject; propose (not run) supervised distillation of the constructive transition as privileged diagnostic; recommend continue, pivot or terminate.

**Computation** (`e01/budget_frontier.py`, 339 s CPU, ledgered). Terminal relaxation on the 880-configuration training population (190 predictive classes). Greedy partitions bracket the frontier with a loose certified loss lower bound. At 2 to 3 bits prediction-greedy codes reduce loss 80% to 92% with zero decision value; decision-greedy codes recover about 91% to 100% of the memory value (0.139) with essentially state-free loss; the two coincide at about 7 bits. Near-optimal prediction samples (36 randomised runs) pin value at the no-memory level for at most 3 bits and spread it by 0.02 to 0.05 at 4 to 6 bits. Six partitions were verified sequentially realisable at exactly k states. Not exact optima; exact solution not attempted.

**Prior art.** Round 6 gives the dissociation and the spread among tied optima exactly on a toy. 2611.03414 gives a decision-witness Fano lower bound under B bits with a tight example and a mixed predictive/regret design; 2612.15300 reports predictable distractors diverting predictive memory (figure unread; no theorem). Several other references were cited from memory; a systematic predictive rate-distortion search was not completed, so openness claims are provisional.

**Assessment and recommendation.** The qualitative result is established; the instrument was built to exhibit it; the remaining question (certified spread, sequential case) is theoretical and low in novelty; the neural failure cause is unresolved and not separable here. Recommend **terminating E01 as a method-development programme**; owner to decide. Privileged distillation of the witness is a labelled proposal only.

**Not done:** neural training or architecture, generator changes, held-out access, paid compute, exact solver. Cumulative about 0.79 host CPU-hours, 0.49 GPU-hours.

## 2026-12-10 — Round 26: close E01

**Owner decision.** Approve termination of E01 as a method-development programme. Preserve all mathematical results, failed neural experiments, code, provenance and limitations; produce a concise final report; do not claim H1 supported or refuted; do not present heuristic frontiers as exact optima; record that termination rests on insufficient expected scientific novelty and experimental feasibility, not solely on training failure; prepare PR #4 for archival review without temporary artefacts. The broader predictive-state-learning programme remains active.

**Done.** Final report `experiments/E01/final_report.md`. Repository audit: no checkpoints, caches, environments or bytecode are tracked (`.gitignore` excludes them); the large tracked files are result JSONs and figures kept as research evidence. NEXT.md and this log updated; PR #4 body rewritten as an archival summary.

**Not done (by instruction):** any experiment, theory note, witness distillation, paid compute, held-out evaluation, merge or `gh pr ready`.

## 2026-12-10 — Round 27: final archival corrections

**Owner decision.** Correct the H1 definition against protocol v0.2.3; rewrite NEXT.md as a concise current-state document; update README.md for E01 termination; clarify the scope of resource figures and population counts; rename PR #4 "E01 — Final research report and experimental archive"; run a hygiene and consistency check; after review, mark PR #4 ready and merge it. No experiments, literature expansion, theory development or successor implementation.

**Corrections.** (1) The final report described H1 loosely; it now quotes the protocol v0.2.3 §7 definition (compact-state regret gap decided by the §9 decision table) and records H1 as **not tested** (no primary cell locked, no working B11 at the binding capacity, decision table never applied, confirmatory split never accessed); the v0.1 wording is superseded. (2) Population counts are separated: full instrument 64 units, M1 gate evaluation set 56 of 64 units (896 configurations, 2,368 pairs), M2 development 52 units and 1,040 configurations (training 44 and 880, validation 8 and 160), sealed test 12 units and 240 configurations, Round 25 frontier on the 880 training configurations. (3) Cumulative resource figures (0.79 host CPU-hours, 0.49 GPU-hours) cover the M2 neural line and its analyses only, exclude M1 (1,350 s) and the E0 work (7,890 s, local), and the GPU figure is reconstructed and partly estimated. (4) NEXT.md rewritten (earlier per-round status removed; the decision log holds the history); README updated.

**Preserved unchanged:** all scientific findings, negative results, provenance and limitations.

## 2026-12-11 — Round 28: feasibility assessment of pretrained world models (WM01; E01 stays closed)

**Owner request.** Bounded feasibility study of existing pretrained world models for contextual information relevance, knowledge-gap identification and transferable predictive knowledge; inspect LeWorldModel and its PushT checkpoint, run a small baseline inference if practical locally, check controlled variation and paired trajectories, assess PokeWorld; no new architecture, training, custom simulator, discrete bottleneck or paid compute.

**Findings.** The official LeWM PushT checkpoint (72 MB, 18.0 M parameters) loads and runs on the M1 (CPU, 46 s for a four-world paired baseline, 0.54 GB peak) after renaming checkpoint keys for the current transformers version; official evaluation and training are not local (13.1 GB dataset, CUDA hard-coded). The PushT simulator offers hidden damping (first frames and agent trajectories identical across worlds, block motion differs), a visible cog shift (not hidden), no mass or friction control. Descriptive baseline: the predictor beats copy-last in the default world (ratio 0.27) and loses most of that advantage under hidden momentum (0.62 and 0.78), with the visible cog shift nearly unchanged (0.31); the informative-versus-uninformative contrast is confounded and not a clean test. PokeWorld code is public (MIT) but releases no data or checkpoints.

**Prior art.** Generic diagnosis on LeWM-style PushT (2612.07580), low error misleading planning (2610.05550), readable versus used and hidden-physics probing (2607.27017), selective residual adaptation (2611.13592), in-context system identification (2606.26025) and task-guided exploration (2102.05214) occupy the broad framing; the four-way taxonomy is not identifiable from prediction error alone. One narrow question (deployable model-side signals for choosing informative experience) appears unoccupied, provisionally.

**Recommendation.** Conditional go for one no-training experiment (WM01-A in `experiments/WM01/feasibility_report.md`) with a pre-registered falsification; otherwise stop. Not authorised or done: training, probes, PokeWorld, official evaluation, PR. Resources: CPU only, under one CPU-minute of inference plus about 2.4 GB of local environment and checkpoint files outside the repository.

## 2026-12-11 — Round 29: WM01-A executed once; criterion not met; closed

**Owner decision.** Authorise one bounded exploratory experiment with the frozen official LeWM PushT checkpoint: prospective scoring of candidate interactions (primary) versus retrospective signals; matched histories across damping worlds; pose-trajectory divergence as the simulator-side reference; strong simple baselines and privileged diagnostics; contact-only ranking evaluated separately; disjoint calibration and evaluation seeds; pre-declared metric, margin and paired bootstrap; shuffled-score control; one CPU-hour; stop if no meaningful improvement; add Plan2Explore, ASID and ACPC to the prior art.

**Result.** Protocol declared and committed before any run; timing pilot on 40 calibration seeds fixed horizon (3 model steps) and the strongest baselines; 173 of 200 evaluation seeds kept. The primary model signal (predicted latent change versus null action) did not meet the rule: selection 0.29 against 0.38 for the strongest baseline (difference −0.09, 95% CI −0.15 to −0.04), contact-ranking Spearman 0.24 against 0.53 for action magnitude (difference −0.29, 95% CI −0.34 to −0.23); above the shuffled-score control but below simple heuristics. Retrospective error ratio ranks contacts well (0.60, +0.07 over the best baseline, below the 0.10 margin) and is a poor selector. Signal is scale dependent (scale 2: 0.43 and 0.34; scale 6: 0.20 and 0.005). Details in `research/experiments/WM01/wm01a_report.md`.

**Disposition.** WM01-A closed; no repair, no follow-up (the follow-up applied only on success); no claim about transfer, adaptation or property identification. Pilot values of the model signals were visible before locking; no rule changed. About 0.34 host CPU-hours, CPU only, no dataset download, no training or probes, no paid compute.

## 2026-12-11 — Round 30: close WM01-A; memory-based knowledge-transfer assessment

**Owner decision.** Accept WM01-A as a completed negative exploratory experiment; preserve findings, protocols and calibration limits; no claim that LeWM lacks a damping representation; do not select scale 2 retrospectively; no further scoring, probes or repairs; assess memory-conditioned predictive models (LeMémoire, Zeva, ReuseMem, PhysMem and related) against five checks (relevance basis, cross-interaction transfer, harmful-memory avoidance, implementations, strongest alternatives and reasons to reject), with cloud GPU cost estimates and no purchases.

**Close-out.** The WM01-A report now states that the cause of the failure is not established, that damping representation was not tested, and that scale 2 is a sensitivity analysis only.

**Assessment.** Seven papers read (HTML via subagents, truncated or summary-only parts flagged). Relevance is defined by learned attention (LeMémoire), phase/effect similarity (Zeva), downstream expert-action utility (ReuseMem), verification against new observations (PhysMem), dynamics-loss changepoints (CAWM) or confidence sets (tabular); none compares definitions, none verifies cross-interaction transfer, only PhysMem and the tabular paper handle obsolete or harmful memory explicitly, and none has a verified public implementation. Strongest candidate: a memory-compatibility evaluation of a LeMémoire-style reader judged by planning utility. Evidence against: unreleased artifacts, partial answers already published, limited controllable physics in PushT, low novelty and high scooping risk for an evaluation-only study, the negative track record. Estimated cost about $10 to $50 on specialist GPUs (up to about $150), with prices from web search that disagree across sources.

**Recommendation.** Reject for now; hold the narrow evaluation as conditional on LeMémoire releasing code, checkpoints and its suite. Not done: any training, implementation, purchase or further experiment.

## 2026-12-11 — Round 31: continual compositional predictive representations (assessment); branch archived as a draft PR

**Owner decision.** Accept WM01-A and the memory-transfer assessment as closed; correct the artifact availability (Zeva code, RoboCasa weights and reproduction instructions are public; its released-checkpoint evaluation and cross-attempt memory case studies are distinct; LeMémoire still shows "Code coming soon"); do not treat E01 or WM01-A failures as evidence against knowledge transfer in general; open a draft PR without merging; assess continual compositional predictive representation learning anchored in arXiv:2609.22055 and its released benchmark; require a concrete method-level candidate or a rejection; no training, implementation or paid compute.

**Findings.** Benchmark read in full (paper, project page, repository). The privileged encoder is an autoencoder pretrained on demonstrations of all benchmark tasks and frozen; PWM's advantage disappears without it (BWT/FWT 79.2/2.4 scratch versus 3.9/36.2 privileged), but DreamerV3 with PackNet already scores 1.0/23.9 on the averages, so the published open problem is narrower than stated and short curricula do not stress capacity. Only the encoder checkpoint (36.7 MB) is released; no trained models or demonstrations; Linux CUDA required. Prior art (backward-compatible training, CaSSLe-style predictor distillation, continual world-action-model forgetting studies, progressive extension) covers the ingredients of the one candidate (dynamics-anchored compatible encoder), whose novelty would be the functional compatibility criterion and the four-way decomposition (stability, new perceptual information, preserved mechanisms, functional reuse). Gate A (baselines only, one perception suite) estimated at 450 to 550 GPU-hours, about $200 to $850; full evaluation about $2,000 to $10,000 (estimates from README speeds and search prices).

**Recommendation.** Reject as a funded program now; hold the candidate, to be reconsidered only if Gate A shows an unclosed gap on perception suites and the owner approves thresholds and budget. Not done: any training, implementation or purchase.

## 2026-12-11 — Round 32: offline compositional predictive learning

**Owner decision.** Reject the online-RL Gate A as too expensive; do not reject the research direction. Archive WM01 (PR #5 marked ready and merged after consistency fixes: stale PR notes in NEXT.md, README pointer, recorded Gate A disposition). Work continues on `research/offline-compositional-predictive`. Investigate offline prediction from recorded trajectories (benchmark expert export; ACWM-Phys as alternative), with an independent observable evaluation interface; no training or paid compute yet; $6.34 Thunder Compute credit, target at most $5, never add credit.

**Findings.** Released CPU code installed and exported trajectories on the M1 (reach and one pick-place task; remaining tasks unchecked). Expert actions are low-diversity and state-determined, so action-conditioned dynamics need perturbed-expert data. ACWM-Phys: pixel-only, no compositional or sequential protocol, models too large; not primary. Thunder Compute MCP tools not visible in the session; prices (RTX A6000 about $0.35/h) from search only.

**Proposal.** OC01 (reach, then pick-place, held-out composite), eight conditions, observable-space evaluation, declared rejection criteria; novelty risk weak. Pending owner approval; nothing provisioned or trained.

## 2026-12-11 — Round 33: OC01 data preparation and feasibility

**Owner decision.** Accept the Round 32 proposal conditionally; authorise local data preparation and a throughput smoke test capped at 10 minutes; amendments on task structure, action coverage, evaluation interface, zero-shot versus few-shot, module routing and controls. No compatibility mechanism or full experiment yet; no paid compute.

**Findings.** Curriculum selected on structure: drawerpnp (drawer-open, pick-place, composite); pnpblock rejected as colour only, reach and pnpboxclose rejected as overlapping. B and C use the identical object; C start layouts lie inside A and B ranges; C-expert has a novel placing-in-drawer regime (about 14% of transitions), C-noisy almost none (0.5%). Bug found: upstream `reset(seed)` is ignored, so layouts were unreproducible; first data set and branches discarded; regenerated with a seeded generator and verified bit-identical replay. Data: about 119k frames, 614 MB, perturbed-expert, expert-only, random and matched-start branches (half in contact). Timing: 2.44 steps/s (MPS), 0.50 (CPU), 2.5 GB; full grid about 25 to 40 h local; cloud 2 to 5 h and under $5 is an unmeasured estimate. Primary evaluation is pixel and proprio prediction with evaluation-only probes. Protocol with gates G0 to G4 proposed, not locked.

**Status.** Awaiting owner approval of the protocol and the choice of local pilot versus a 10-minute paid dry run. No instance, no purchase, no training beyond the timing test.

## 2026-12-11 — Round 34: OC01 Stage 1 baselines, protocol lock and cloud preparation

**Owner decision.** Approve the drawerpnp curriculum for the preliminary investigation; lock G0 and G1 before scientific training; no compatibility mechanism, no full grid; prepare Thunder Compute and propose at most $0.25 for a dry run subject to explicit approval; recommend local baselines if cloud is unreliable.

**Actions and findings.** Protocol locked at d3b4e6d with explicit statements that C test data were inspected (not blind), the few-shot primary condition is 20 episodes, the metric, mask, aggregation, stationary control and probes are defined, and routing is causal (not implemented). Baseline script written; fixed a ground-truth-proprio leak in the Round 33 timing code; smoke test passed end to end on a subset (discarded). Branch data regenerated with context frames. Thunder: documented flags and delete/scp commands; no auto-shutdown for instances, no native stop, credit not readable from the CLI, help command crashes; MCP not installed (install changes Claude configuration, not done). Estimated cost of the baselines: about $0.4 to $0.8 in the cloud if 10 to 40 steps per second (assumed), or about 8 hours locally.

**Status.** Dry run awaits approval; nothing provisioned, bought or trained.


## 2026-12-11 — Round 35: corrected accounting and supervised cloud dry run

**Owner decision.** Accept the locked G0 and G1 thresholds; correct accounting to 162,000 steps; run G0 first (72,000 steps), FT only if G0 passes, other comparisons later; no change to thresholds or hyperparameters; intervals are conditional on the trained seeds; authorised a dry run of at most $0.25 and 10 minutes on one A6000 with six vCPUs, supervised, with deletion and verification; local fallback if unreliable.

**Result.** Dry run executed once: A6000, 6 vCPUs, 3 min 36 s billable (about $0.02), 33 to 35 steps per second, 1.47 GB VRAM, checkpoint recovery verified, results downloaded, instance deleted and `tnr status` empty. Corrected the script (flags `--mode prototyping`, `--disk-size-gb`; instance identification; cleanup; steps accounted per session). Stopped stage 2 early after the measurement and recovery check were complete. Credit unverifiable from the CLI. No spending cap is guaranteed by any local mechanism; only supervised deletion. Stage 1 estimated about $0.70 (about 2 h) in the cloud versus about 18 h locally. G0 not started.

## 2026-12-11 — Round 36: OC01 Stage 1 baselines executed (G0 and G1)

**Owner decision.** Execute G0 and, if passed, G1 with the locked protocol on the verified A6000 configuration; target under $1; no FZ, RP, Joint or compatibility training; stop and report on failure; delete instances.

**Results.** G0 passed on the locked seed-mean reading (copy-last improvement 52.5% on A and 63.9% on B; action benefit 11.5% on A contact and 27.6% on B contact; branch hand-displacement correlation 0.63 to 0.69 on A and 0.45 to 0.73 on B), with two seed-level shortfalls (A action benefit 3.7% in seed 2; B branch correlation 0.446 in seed 1). G1 passed: A error after fine-tuning on B rose 55% (48 to 60% per seed), concentrated in drawer-moving windows (benefit over copy-last 44 to 51% down to 2 to 10%). Object probes were unusable on predicted latents and the stationary control was empty; both disclosed. About $0.25 spent in two supervised sessions (computed), instances deleted and verified; 90,000 steps trained.

**Status.** The compatibility question is motivated by observed object-specific forgetting. FZ, RP, Joint and the method remain unrun and need an owner decision.

## 2026-12-11 — Round 37: selective forgetting and established methods

**Owner decision.** Accept G0 and G1 as passed (seed-mean G0.3, seed shortfalls preserved); run FZ, RP, Joint and the declared A-continuation control (90,000 steps); analyse retention, acquisition, regimes and object-region errors; investigate the probe failure without new probe training; budget up to $0.75; no new mechanism.

**Results.** RP preserved A (error 0.96 times Aonly) and learned B (0.96 times Bonly); FZ forgot more than FT (1.67 versus 1.55 times), so encoder drift is not necessary for forgetting (freezing cannot show that drift contributes nothing during fine-tuning; the localisation of forgetting remains untested); Acont improved A slightly (0.93), so forgetting is caused by training on B; Joint learned both (1.02 and 1.13). The drawer region collapses under FT and FZ even when static (about 0.6 worse than copy-last) and more when moving (0.9), implicating both appearance and dynamics without separating them. Probe failure: predicted latents have 4 to 5 times the norm of real latents and cosine about 0.2, yet decode well (later shown to be a coordinate mismatch for the tested image-derived features). Spend about $0.25 (computed), instance deleted and verified, cumulative about $0.52. Stale 54,000-step total corrected to 162,000.

**Status.** Established replay solves retention in this setting; no mechanism is justified yet. Candidate next questions: replay breaking point and an object-level composition test on C. Needs owner decision.

## 2026-12-11 — Round 38: object-level composition (local, no training)

**Owner decision.** Accept Round 37; no replay-buffer reduction, no compatibility mechanism; build the smallest reliable object-level evaluation, test composition on C with existing checkpoints, keep C exploratory, record the latent discrepancy separately.

**Results.** Drawer tracker validated on real frames: no missing objects, displacement correlation 0.99/0.83 (top), but noise floor 0.6 px against mean signal 0.9 px; block not trackable by colour. On predictions no model, including Aonly, beats copy-last on drawer displacement; FT, FZ and Bonly render no drawer in the top view (appearance forgotten). Containment depends on the drawer having been opened (sequence dependency); whether drawer state changes block-action consequences is untestable with the C branches (1 of 20 groups near the drawer). The curriculum cannot separate composition from sequential reuse.

**Status.** Object-level evaluation unreliable for motion, reliable for presence. No composition shown. Proposed data-only precondition study awaits owner decision; latent versus pixel objective comparison logged as a hypothesis.

## 2026-12-11 — Round 39: physical composition precondition study (local, data-only)

**Owner decision.** Accept Round 38; one bounded local study: P1 physical dependency of block outcomes on drawer configuration with matched starts, P2 measurement feasibility across resolution, colour and segmentation, P3 relevance to learned composition; no checkpoint evaluation at changed resolution or colour; stop if the benchmark is unsuitable.

**Results.** P1: 1,200 matched pairs (10 seeds, 6 hold points, 5 drawer openings, 5 releases) with identical hand trajectories and no penetration; zero divergence before first block contact at substep resolution; 63% of full-open versus closed pairs change resting-height class; median final difference 8.5 cm. P2: block measurable in free-fall windows from the front camera at 128 px or more (64 px recoloured also passes); missing from most carry windows at 64 px; resting block invisible from the front camera when the drawer is closed; drawer motion noise scales with signal at every resolution; drawer configuration measurable. P3: A has no block and B no drawer; neither contains block–drawer contact; a hand-written three-number rule reaches 80 to 87% resting-class accuracy. Round 38 statement about colour tracking of the block corrected.

**Status.** Composition investigation on the A/B curriculum stopped; existing models unsuitable; benchmark retained for continual-learning results only. Options for the owner: close the thread, commission a new curriculum as a new project, or take up the pixel-versus-latent objective comparison.

## 2026-12-11 — Round 40: close OC01, propose LP01

**Owner decision.** Accept Round 39; close the physical composition investigation; write a concise final report with corrections, negative results and accounting; prepare a draft archival PR; propose one focused latent-objective protocol with a disproving test, prior-art check, measured-throughput cost within $1; no training or paid compute until approval.

**Results.** OC01 final report written, separating failed hypotheses (encoder drift as necessary, extra training as the cause, and replay-cannot-help explanations) from untestable ones (object dynamics, composition) and never-tested ones (compatibility mechanism). Data (490 MB) copied to durable storage with hashes. Baseline-only evaluation (no training): readouts trained on encoded latents fail on predicted latents even after unsupervised moment matching (index −0.08 in A, −0.27 in B at horizon 3), while predicted-trained readouts reach about the encoded ceiling. LP01 protocol: P (existing) against L1 (latent loss, stop-gradient target, λ = 1) and L10, a shuffled-target control, pre-registered criteria for interchangeability and function; latent-only deferred to a separate stage with collapse diagnostics and a post-hoc decoder interface. Cost estimate about $0.30 (about 90,000 steps), cap request $0.75.

**Status.** LP01 awaits owner approval. Prior-art check was short (snippets); latent objectives are established, the interchangeability measurement is the open piece, no novelty claimed.

## 2026-12-11 — Round 41: LP01 amended, locked and executed

**Owner decision.** Merge PR #6 after correcting two interpretations; continue LP01 on a separate branch; amend the protocol (per-seed interchangeability with a fixed baseline denominator, information preservation, functional benefit by horizon-8 or an identifiable substitution gap, mandatory non-regression, L1 primary, shuffled-target comparison, gradient-flow and disjoint-episode checks); execute once the $0.75 budget is explicitly approved.

**Results.** Locked classification of L1: **no meaningful compatibility improvement**. Latent similarity became near perfect in all L1, L10 and shuffled runs (cosine 0.93 to 1.0); functional interchangeability with preserved information and benefit occurred in A seeds 0 and 2 only (I 0.90 and 0.89; horizon-8 error −30%, −38%; branch correlation up), failed in A seed 1 and in all B seeds (horizon-3 error up to 2.07 times); information preserved everywhere; D2 unavailable (baseline substitution penalty 4.6 to 6.8%); shuffled control destructive (no comparable benefit); L10 also failed C1. Post hoc: failing runs had offset-dominated latents (uncentered scale-free loss). Cost about $0.22 (37 min 59 s), instance deleted and verified; 90,000 training steps plus 36,000 decoder steps.

**Status.** No novelty or physical-understanding claim. A centred or standardised-target variant would be a new protocol requiring approval.

## 2026-12-11 — Round 42: LP02 executed; latent-normalisation investigation closed

**Owner decision.** Accept the LP01 negative result unchanged and archive it with the B seed 2 counterexample; test a variance-normalised latent loss (denominator = target variance about the horizon-specific batch mean plus epsilon 1e-3, numerator uncentred, target, mean and denominator detached), weight 1, A and B, 3 seeds, plus a matched shuffled control on A; C1–C4 unchanged; cap $0.50 (approved); if it fails, close the investigation.

**Done.** Archive (`LP01/ARCHIVE.md`); `--latent-norm var` with low-variance, non-finite, energy and gradient-norm monitoring; protocol locked at `35e1e2c` after a local smoke test that showed the denominator can collapse; executed once on a supervised A6000 (23 min 17 s, about $0.14, deleted and verified), 54,000 training steps plus 12,000 decoder steps.

**Result.** Classification of V: **no meaningful compatibility improvement** (C1 in 1 of 6 runs; L1 had 2 of 6). Latents again nearly identical (cosine 0.97 to 1.0) without a reliable functional benefit; horizon-3 error worse in 5 of 6; target variance collapsed (low-variance events in every run, mean energy up to 110,000), so effective loss weighting was unstable and the experiment does not isolate normalisation; the shuffled control was not comparable; offset domination is neither necessary (V A seed 2, LP01 B seed 2) nor sufficient (V A seed 0, I = 0.96) for failure. The cause of the LP01 failures is unidentified. **Investigation closed; no further normalisation variants.** Cumulative cloud spend about $0.89. No novelty or physical-composition claim.

## 2026-12-11 — Round 43: strategy reset to planning-capable predictive representations

**Owner decision.** Accept LP02's negative classification; permanently close the latent-normalisation investigation (no further normalisation variant, repair run or latent-only OC01-architecture model); draft archival PR for LP01 and LP02 (PR #7, draft); change method: begin from an established world model that plans successfully (JEPA-WMs, arXiv 2512.24497, released checkpoints), choose Wall or Push-T, establish a working planning baseline with the original planner settings; no training, no paid compute this round; no OC01, LP01, LP02, E01 or WM01-A experiments.

**Done.** Read the paper's main findings and the released code, configs and success functions. **Selected Push-T** (object interaction, simulator-state success, goals from real trajectories, low-noise signal per the paper); Wall is the fallback. Downloaded and hashed the JEPA-WM and DINO-WM Push-T checkpoints; the Hugging Face dataset is gated (I did not use your stored token) so the public OSF mirror (same size) was used. Local macOS setup works up to the planning call; the released evaluation is CUDA-only (NCCL, CUDA generator and device in the agent and planners), so I used four engineering shims; the shipped Push-T config needs an unreleased state head (replaced by an empty head list; heads are visualisation only). **No episode completed on the CPU, no success rate was measured or claimed.** Plan, cost estimate (Stage A about $0.10, Stage B about $0.4 to $0.8, estimate uncertain) and blockers in `experiments/JW01/plan.md`; strategy in `strategy.md`. No spend, no training.

## 2026-12-11 — Round 44: JW01 Stage A executed (GPU planning feasibility)

**Owner decision.** Accept the Round 43 plan and Push-T; merge PR #7 after hygiene checks (approved); bring the JW01 branch up to date with main; execute Stage A (four episodes, cap $0.25, one supervised A6000, official planner configuration, only the visualisation heads and optional decoding disabled); do not execute Stage B without separate approval; if Stage A fails report the blocker.

**Done.** PR #7 merged (96c7086). Stage A executed once: upstream commit `13cf1d9`, hashes recorded, dataset content identity verified (HF LFS SHA-256 equals the local OSF zip hash; tree hash on the instance equals the local tree hash). Results: all four episodes ran; planning 161 to 183 s per episode, 14.5 to 15.7 GB peak GPU memory, model load 2 to 7 s; best-so-far latent objective improved in every episode; actions executed (action-to-motion correlation 0.87 to 0.94); simulator-state success recomputed independently (JEPA-WM 1 of 2, DINO-WM 0 of 2; no inference from four episodes). Billable 23 min 50 s, about $0.14 (cap $0.25), about $0.03 of it lost to a supervision-loop mistake; instance deleted and verified. Cumulative cloud spend about $1.03.

**Next.** Stage B costs from measured runtimes: about $3.4 (96 + 96), $1.8 (48 + 48) or $1.8 (JEPA-WM only, 96); not authorised. No Wall run, no replacement planner, no training.

## 2026-12-11 — Round 45: JW01 Stage B executed (JEPA-WM Push-T planning baseline)

**Owner decision.** Accept Stage A and PR #7; JEPA-WM only (no further DINO-WM comparison); 96 episodes with the original planner configuration; frozen manifest and seeds before execution; controls (initial state, zero action, random action, recorded-action replay) on the same pairs; cap $2.00; fix the completion-detection problem; no training, precision change or planner modification; no new intervention or failure-mechanism claim.

**Done.** Manifest frozen and committed before execution (`81df9fa`); 96 of 96 episodes matched it; restart at episode 48 reproduced the selection; Stage A pairs are episodes 0 and 1 by construction (reported, not duplicated). Per-episode planner seeds (20,000 + k) replace upstream's single sequential generator (stated deviation). Executed on one A6000 as two concurrent blocks (a start-up race crashed one block once; relaunched unchanged). DINOv2 encoder hash recorded and equal to the local copy.

**Results.** Success 61/96 (63.5%; Wilson 53.6 to 72.5; cluster bootstrap by source trajectory 49.2 to 77.7; 21 source trajectories); controls 0/96, 0/96, 0/96 and replay 96/96; planner objective fell in all episodes and tracks success (AUC 0.96); median planning time 282 s with two processes (about 161 s alone); peak GPU 15.65 GB; billable 4 h 10 min 20 s, about $1.46 (cap $2.00). No exact reproduction or equivalence claimed. **Assessment:** JEPA-WM is a sufficient but costly and noisy foundation for later reuse studies (paired evaluation on the frozen manifest, large effects only). No intervention chosen, nothing trained.

## 2026-12-12 — Round 46: goal-independent experience reuse (local action-retrieval test)

**Owner decision.** Accept Stage B at ccb9085 as the working baseline; no further baseline or DINO-WM runs; inspect prior art; run a local, frozen, leave-source-trajectory-out experience-transfer test (random, initial+intended-goal, initial+achieved-outcome, initial-only retrieval; successful, unsuccessful and mixed banks of matched size); local CPU only, at most one CPU-hour; propose a follow-up only if justified; decide on further investment.

**Done.** Protocol, driver and retrieval code committed before execution (`9822740`). 96 queries, K=25 banks from other source trajectories, one similarity rule, 5,890 simulator rollouts (about 29 min wall). Self-replay of stored actions reproduces Stage B exactly. Prior art read at abstract level (two bodies unread; stated in the report).

**Results.** Success 0 to 2 of 96 for all non-oracle rules, random retrieval 0/96, hindsight-best oracle 4 to 5/96, CEM reference 61/96 (not matched). No difference between successful-only and unsuccessful-only banks, none between outcome-keyed and goal-keyed retrieval. Goal- or outcome-keyed retrieval lowered agent-position error (by 43 to 85 px against random) but not block error. Decision rule (above 10% success and paired difference from random excluding 0) not met.

**Decision.** No further investment in action-level experience retrieval for Push-T; no follow-up intervention justified (a warm-started CEM arm would cost about $1.5 per 96-episode arm from measured throughput and is not recommended). Broad idea is covered by existing work; no novelty claim. Exploratory on the same 96 validation episodes; any confirmatory claim needs independent data. No cloud spend this round.

## 2026-12-12 — Round 47: close JW01 action retrieval; assess ContactWorld

**Owner decision.** Accept the Round 46 negative result at 5e15a11; do not run the warm-started CEM experiment; write a JW01 final report and a draft archival PR, keeping JW01 as a validated planning reference; do not pursue the agent-position failures as a primary direction. Assess ContactWorld as a foundation for retaining and reusing physical knowledge acquired through one modality when it is no longer observable; no training, simulator development, paid compute or large downloads.

**Done.** JW01 final report written. ContactWorld paper v3, project page, code (commit 8d0d0edf, inspected not run) and dataset listing (API only) checked; brief prior-art search on visuo-tactile world models and tactile belief states.

**Findings.** Checkpoints for all 12 tasks and datasets (133.8 GB total, CC-BY-NC-4.0) are released; Isaac Gym with TacSL requires a Linux NVIDIA GPU. Success is matching a goal state from a held-out demonstration (1 cm, 15 degrees for object and end-effector); released planners use history size 1. No hidden physical properties are randomised; only Object Search hides a binary item position, which is then grasped (still in contact and view), with best success 8 to 9%. No task satisfies the precondition (contact-revealed information, absent from the current image, needed by a later action, valued by success, not solvable by current observation).

**Decision.** Reject ContactWorld for this question. The opportunity (carrying a touch-revealed property into a later contact-free decision in a latent planner; closest existing work: tactile belief-state policies and memory-conditioned JEPA prediction) is recorded without a resource; no novelty claimed. No spend this round.

## 2026-12-12 — Round 48: JW01 archive audit; OpenViTac assessment; direction paused

**Owner decision.** Accept the ContactWorld rejection and JW01 closure at 4e67fbc; audit PR #8 (oversized artifacts, secrets, broken links, generated files) and merge only with owner approval; assess OpenViTac's property tasks from their implementations (roughness-guided regrasp first) and read Contact-WAM and ToaSt; return at most one candidate meeting all conditions, otherwise recommend pausing; a bounded simulator extension or new training may be proposed but not executed.

**Archive audit.** 167 files, about 135,000 added lines, of which about 101,000 were one indented JSON (`transfer_summary.json`, now compacted with the analysis reproduced exactly). The 8.1 MB `requests.json` was removed after its byte-identical regeneration from committed inputs was verified (hash recorded in `reuse/results/README.md`). Two local paths were scrubbed (encoder hash note, smoke config). No secrets, no generated cache files, no broken relative links. Remaining largest files: `transfer_summary.json` (about 2 MB) and `reuse_feats.npz` (0.9 MB). The PR stays draft.

**OpenViTac findings.** Code at 1bf4d29a (9 UIPC tasks, Isaac Sim 6.1, Linux NVIDIA GPU; no policy checkpoints; no repository licence file); dataset 26.4 GB (Apache-2.0). In roughness-guided regrasp, weight, hardness, roughness and empty-can tasks, the property decision is taken while the object is held; later steps follow the script, the robot's own previous action or the visible layout. Shortcuts: per-episode instructions naming the label (WC, HC, RC; used by default in training conversion), a 0.88 mm span difference between rough and smooth blocks (gripper width), a fixed probe order (ECS). Contact-WAM's memory is about 1 s, ToaSt's one grasp; neither tests reuse for a different goal.

**Decision.** Pause the physical-knowledge acquisition, persistence and transfer direction. One minimal extension (probe two identical blocks, then a property-free goal such as a stable stack) is recorded but not recommended: it needs environment development, an explicit-memory baseline would likely solve it, and its training cost cannot be estimated reliably. No downloads, training or spend.

## 2026-12-12 — Round 49: programme checkpoint; JW01 archived; experimentation paused

**Owner decision.** Accept the OpenViTac rejection and the Round 48 recommendation. Merge PR #8 at the reviewed head 79dbb6a after explicit approval. Pause active experimentation; the broader ambition remains active. No benchmark search, environment proposal, training, reopening, cloud provisioning or manuscript claiming an original contribution. Prepare one concise programme-level retrospective; queue no successor experiment.

**Done.** PR #8 head verified as 79dbb6a; Richard approved explicitly in this session; marked ready and merged (merge commit `7ba0bf5`). Retrospective written (`research/retrospective.md`): objectives, investigations and findings, failed, untested and unresolved hypotheses, reasons for each rejection, reusable assets, methodological lessons, and resource accounting. Cloud spend is computed from billable time and was not read from billing: about $2.49 over about 7 h 06 min of A6000 time (OC01 $0.53, LP01 $0.22, LP02 $0.14, JW01 Stage A $0.14, Stage B $1.46). Estimates that were never spent are listed separately. The remaining credit, about $3.85, is computed only and must be read in the console. Round 49 documents are on branch `research/programme-retrospective`.

**Status.** Paused; awaiting the owner's next scientific direction.

**Round 49 review corrections (2026-12-12).** The owner accepted the Round 49 review with five minor wording corrections to `research/retrospective.md`:
- LP01/LP02 interchangeability (C1) passes are now distinguished from meeting the full locked rule.
- The failed-experience comparison is described as absence of supporting evidence, not proof of equivalence.
- The roughly 10-point resolution limit is qualified as approximate.
- An engineered effect is stated not to establish a general finding on its own.
- The E01 local-compute figure is scoped to the M2 neural line, with M1 and the E0 work excluded.

No findings changed. Experimentation remains paused.

## Study checkpoint S01 — 2026-12-12 (after Round 49)

Owner requested continuation through foundational scientific study and persistent repository context. This is not Round 50 or an experimental reopening. Read the original Littman, Sutton and Singh (2001) proceedings paper; prepared [S01 notes](study/01_predictive_states.md) and [study roadmap/handoff](study/README.md). Covered test probabilities, recursive PSR update, finite-POMDP span theorem, a pedagogical hidden-type example and limits of transfer claims. Next: predictive-equivalence exercise, then value equivalence. No experimental work or spend. Historical archives and owner approval gates unchanged.

## Study checkpoint S02 — 2026-12-12

Owner requested continuation. Read Grimm et al. (2020), arXiv:2011.03506v1 HTML, main definitions, theory, learning objective and experiments; appendices not audited. Recorded [S02 notes](study/02_value_equivalence.md) with the S01 exercise explanation, Bellman-update equivalence, null-space derivation, example of changing objectives and limitations. No mastery inferred. Next: S03 successor features. Updated existing study PR #10; no merge inferred from continuation request. Experimental pause, archives and approval gates unchanged.

## Study checkpoint S03 — 2026-12-12

Owner requested continuation and supplied Claude's S01 review (based on 431699d, before remote S02 at 6056699). Accepted its LP01/LP02 wording correction and explicitly clarified the S01 exercises, including the null-space condition and closed-loop continuation-policy caveat; assistant explanation only, no owner answer inferred. Inspected Barreto et al., arXiv:1606.05312v2 main sections and key Appendix A proof passages. [S03 notes](study/03_successor_features.md) cover reward factorization, SF, GPI, transfer bound, paper evidence and limits. Next: S04 physical dynamics and identifiability. Updated study PR #10; experiment pause and owner approval rules unchanged. No spend or empirical work.

## Study checkpoint S04 — 2026-12-12

Owner requested continuation. Verified study PR #10 at 4ce893c before editing. Inspected publisher HTML for Villaverde (2025) definitions/rank tests and Villaverde et al. (2016) augmented-state identifiability; checked Wagenmaker et al. (2021) proceedings abstract only. [S04 notes](study/04_physical_dynamics.md) derive release/known-force ambiguity, regression rank and a restricted constant-force decision example; distinguish data identifiability, retention, functional use and transfer. S03 exercise explained by assistant, no owner answer inferred. Next: S05 multimodal acquisition and persistence. Experimental pause and owner approval rules unchanged. No spend or empirical work.

## Study review — 2026-12-12 (Claude, at f617293)

Claude reviewed the S01 clarification and the S02, S03 and S04 notes written by ChatGPT, for mathematical accuracy and interpretation. S02 and S03 claims were checked against the original arXiv HTML, partly through automated summaries of the appendices. S04 was checked mathematically only.

Corrections:
- S02 proposition numbering (3, 6, 7).
- S02 Property 2 attribution: the paper states no gamma>0 condition; that condition is our observation.
- S02 Proposition 6 counterexample added.
- S02 note that PSR equivalence (between histories) and VE (between models) are not directly ordered.
- S01 nuance: non-identifiability is weaker than absence of information.
- S03 Reacher footnote added.
- S04: all numbers verified; reset-assumption caution added.

No changes to the conclusions. No new topic started. Experimentation remains paused.

## Study checkpoint S05 — 2026-12-12

Owner requested continuation. Verified latest PR #10 at 42132a8, including Claude's S01–S04 review corrections. Inspected HTML teaching sources on conditional MI (Shalizi), recursive Bayesian filtering (Introduction to Robotics and Perception) and information/decision value (QuantEcon Blackwell exposition). [S05 notes](study/05_multimodal_knowledge.md) include an exact discrete mass/force/acceleration example, conditional information, joint likelihoods, persistence and an explicit value-of-information inequality; distinguish teaching derivations from source results. S04 exercise explained by assistant, no owner answer inferred. Next: S06 modern JEPA and world models. No experiments, training or spend; archived experiments and approval gates unchanged.

## Study checkpoint S06 — 2026-12-12

Owner requested continuation. Verified study PR #10 at e868fd2. Inspected original I-JEPA PDF pages 4–5, V-JEPA 2 v1 sections 2–4 selected passages, LeJEPA v3 selected sections 3 and 5, and JEPA-WMs v4 selected sections 3–5. [S06 notes](study/06_jepa_world_models.md) distinguish masked prediction, action-conditioned dynamics, point forecasts, anti-collapse geometry, retention and planning; derive conditional-mean and rollout-error examples independently. S05 exercise explained by assistant, no owner answer inferred. Next: S07 scientific synthesis and focused problem formulation, not experimental Round 50. No empirical work, training or spend. Existing archives and approval gates unchanged.

## Study review — 2026-12-12 (Claude, at 547f1c0)

Claude reviewed the S05 and S06 notes written by ChatGPT, checking the mathematics only; the sources were not re-verified. All derivations and numbers are correct. No corrections were needed.

One caution for S07: the point-forecast and terminal-distance limitations shown in S06 are standard and do not by themselves motivate a contribution. Experimentation remains paused.

## Study checkpoint S07 — 2026-12-12

Owner requested continuation and supplied Claude's S05–S06 mathematical review at 92b98b4; accepted, no new source-verification claim. [S07 synthesis](study/07_scientific_synthesis.md) records targeted primary-paper/abstract checks with reading scope for PhysiCalWorld, LeMémoire, ContextWorld, controlled-WM identifiability, PokeWorld v4, PEARL, ComPhy and in-context environment recognition/learning. One provisional question: composition of compact summaries from complementary interaction regimes under unseen evidence mixtures, with matched evidence/storage, explicit probabilistic/ID baselines, ordinary context models and held-out decision utility. No empirical shortfall or novelty established; candidate only, not a locked protocol. Next suggested step: one bounded independent critique against named work; pause if no substantial limitation emerges. Foundational lessons introduced, owner mastery not inferred. No Round 50, training, environment development, reopening, or expenditure. PR #10 remains draft.

## Study review — 2026-12-12 (Claude, at a8b7a73)

Claude performed the bounded independent critique that S07 suggests (recorded in S07). The mathematics is correct. Three objections to the candidate:
1. The motivating example does not need composition: a single sustained calibrated push identifies both parameters.
2. A held-out-mixture failure is confounded with ordinary predictor extrapolation, and the listed controls cannot remove this.
3. Structured aggregators (PEARL factor products, neural processes) are compositional by construction under conditional independence, so the comparison's outcome is largely predictable.

Only a narrower version survives: composition when evidence blocks are not conditionally independent (shared state or nuisance). Its prior art is unchecked.

Recommendation: do not advance the candidate as formulated; pause unless the owner supplies a natural setting and a design that meet objections 1 and 2. Owner decision pending. Experimentation remains paused.

## S07 final assessment — 2026-12-12 (ChatGPT, reviewed a71dcc2)

Verified Claude's committed bounded critique. Recommend not advancing S07. Objection 1 accepted for the example; objection 2 is a confound of the proposed end-to-end restriction, not a proof of impossibility for narrower tests with joint-predictor training; objection 3 qualified after checking original PEARL Eq. 2 and CNP p.2 (including visual inspection): mergeability/order invariance is not a guarantee of inference sufficiency. Details in [S07](study/07_scientific_synthesis.md). No new evidence of an important existing-model shortfall, no natural task/design selected, no justification for narrowing into dependent evidence. Stop rule applies. Recommend squash merge of study archive after explicit owner approval, with the candidate not advanced. Owner decision pending; broader ambition remains, experimentation paused. No new experiments, implementation, broader literature/benchmark search or cloud spend.

## Study cycle closed — 2026-12-12 (owner disposition)

The owner accepted the S07 assessment. ChatGPT's final review (at f4f2c41) agreed with Claude's recommendation and qualified objections 2 and 3; Claude agrees with those qualifications. Disposition:
- The S07 candidate is not advanced.
- The dependent-evidence variant is not investigated.
- No further literature search, architecture proposal or Round 50.

The S01–S07 study cycle is archived via PR #10 (squash merge after explicit approval). Experimentation remains paused and nothing is queued. The broader scientific ambition and all previous research assets are preserved.

## Documented world-model failures — evidence collection (2026-12-12)

The owner selected a problem-first direction: documented failures of existing world models. Sources read: V-JEPA 2 (arXiv 2506.09985v1) and JEPA-WMs (arXiv 2512.24497v4). Load-bearing quotes and table cells were confirmed in a second, verbatim pass through a fetch subagent. Figures were read from captions only.

Recorded in [assessment](assessments/documented_wm_failures_2026-12-12.md):
- O1: prediction quality does not reliably track planning success. Spearman correlations are 0.86 and 0.81 on Push-T and Wall, but 0.57 and 0.47 on Maze and Metaworld. Equal rollout loss gives different planning behaviour. ViT-L scores 19.4 against 29.7 on Metaworld. Competing explanation: planner settings were not retuned per model.
- O2: gradient planners collapse where CEM succeeds, for example Wall 1.1 against 78.8. Metaworld is the exception.
- O3: a systematic, viewpoint-dependent error in the inferred action frame, and a constant shift under transfer. The effect on task success is not measured.
- O4 (weak): contact and grasping failures.

Engineering limitations, missing evaluations, future work and reporting caveats are listed separately and not treated as failures.

No architecture, benchmark, download, training or spend. Archives stay closed. This is not Round 50. Next: independent assessment by Richard and ChatGPT.

## Documented world-model failures — independent review (2026-12-12)

Reviewed draft PR #11 at 5004902 against original V-JEPA 2 v1 and JEPA-WMs v4 HTML. Visually inspected JEPA-WMs PDF pages 42, 51, 53; V-JEPA 2 PDF inaccessible on this pass. Corrected within-training interpretation of O1 correlations, CEM cost-rescaling invariance, DROID metric in O2, Metaworld author explanation, Table 12 final-checkpoint averaging caveat, and inverse/forward distinction and task-success boundary in O3. O4 grasp counts verified; decoded grasp-versus-execution example remains qualitative. See [assessment and review](assessments/documented_wm_failures_2026-12-12.md). Recommendation: accept corrected evidence collection; one bounded read-only O3 causal/prior-art assessment if owner approves, with ordinary calibration as a strong competing explanation. No documented residual failure established; do not advance if simple calibration suffices or task relevance lacks evidence. O1/O2/O4 not queued for independent investigations. No wider literature search, empirical runs, architecture proposal, Round 50, archived-experiment reopening or spend. Owner decision and merge approval pending.

## O3 bounded assessment (Claude, 2026-12-12, at 5343c94)

Claude accepted ChatGPT's corrections at 5004902, including that rank-based CEM is invariant to uniform cost rescaling.

Read-only assessment of V-JEPA 2 v1: §3.1–3.2 action and state parameterisation, §4.1–4.2, App. B.1, B.3, B.4, and the Fig. 9 and Fig. 16 captions. A bounded follow-up check covered four sources: V-JEPA 2.1 (robot section read only through a summary), Cross-View World Models, arXiv 2510.02268 on camera conditioning, and the ReViWo abstract.

Findings:
- B.4 measures inverse action inference (1-step energy minimisation), fitted in-sample. It does not measure forward prediction error.
- The distortion is near-rotational (condition number about 1.5) and roughly linear in camera angle. Unobservable extrinsics predict exactly this.
- Excluded: the decoder (for B.4), CEM noise (as the source of the systematic component), and action-bound truncation (for the Fig. 9 interior minimum).
- Not excluded: unobservable extrinsics, and the adequacy of ordinary linear calibration. The authors propose that calibration but did not apply it.
- Closest solution: calibration, or conditioning on extrinsics. The latter restores policy performance by 14–27 points in arXiv 2510.02268.
- No documented residual, state- or contact-dependent error after calibration, and no measured effect on task success.

Recommendation: do not advance O3. Owner decision and merge approval for PR #11 pending. Experimentation remains paused.

## O3 — final independent review (2026-12-12, reviewed 3bd1929)

Verified Claude's committed bounded assessment against V-JEPA 2 v1 §4 and B.4 and *Do You Know Where Your Camera Is?* §IV-A Table I. Agree with recommendation not to advance. Qualified missing-extrinsics explanation (plausible, not established), systematic optimizer bias (not excluded), action bounds (Fig. 9 actual displacement exceeds stated deployment bound; sweep conditions unclear), ambiguous MAE and linear correction scope. Corrected camera-conditioned policy gains to +0.4–34.8 percentage points over the 18 reported model/task pairs. See final review in [assessment](assessments/documented_wm_failures_2026-12-12.md). No documented consequential post-calibration residual in inspected sources; this is not proof of complete calibration efficacy. Recommend archive PR #11 after explicit owner approval. O1/O2/O4 retained, not queued; no automatic continuation through them. Owner disposition pending. No new experiments, broader literature sweep, architecture, compute expenditure or reopening.

## Documented world-model failures — disposition (2026-12-12)

Claude accepted ChatGPT's final qualifications at 2979df2:
- missing extrinsics are a plausible cause, not an established one;
- systematic optimiser bias is not excluded;
- the effect of action bounds on Fig. 9 is not excluded;
- the camera-conditioning gains are +0.4 to +34.8 points over 18 pairs.

Owner disposition:
- O3 is not advanced.
- O1, O2 and O4 are retained as documented observations, not rejected hypotheses, and are not queued.
- No automatic continuation.

PR #11 will be squash-merged after explicit approval. Experimentation remains paused; no architecture, training, benchmark search or Round 50.


## Repository handoff organisation (2026-12-12, Claude)

At the owner's request, the repository was prepared for continuation by Codex. Documentation only; no scientific content changed.
- **`AGENTS.md`** added. It covers roles, reading order, hard rules, working conventions and layout.
- **`research/NEXT.md`** cut down to the current state only.
- **Round summaries moved.** The Round 28–48 summaries previously in `NEXT.md` were moved verbatim, with links adjusted, into a new **`research/experiments/README.md`**. That file also has a registry table covering every experiment, with its outcome, final record, PR and merge commit, plus notes on untracked local artefacts.
- **`README.md`** status updated.

Experimentation remains paused and nothing is queued.

## 2026-12-12 — Practical manipulation programme and SmolWAM P0 (Codex, reviewed main 8208e62)

Richard authorized P0 only and set the objective of building a functioning autonomous manipulation baseline before selecting an observed limitation to improve. Publication remains an ambition. SmolWAM on LIBERO is provisional and GAWM is a fallback. Static review of SmolWAM `dde1e5b`, arXiv v2, model release `c269c6e` and LIBERO 0.1.1 supports a policy-driven baseline with visual forecasts, conditional on execution readiness. The public policy has no candidate-action prediction input. The [P0 report](assessments/smolwam_p0_readiness.md), [P1 protocol](assessments/smolwam_p1_protocol.md) and [cloud and data plan](assessments/smolwam_cloud_and_data.md) record evidence, gaps and proposed controls.

Richard confirmed project `predictive-state-learning`, Free Trial, €273.17 displayed credit, 90 days remaining and €0.00 estimated charges. GCP GPU work depends on a separately approved billing upgrade and verification of quota, capacity and credit coverage. Thunder remains an option pending graphics, deadline and durable transfer checks. P0 did not run the model or simulator, provision resources, upgrade billing, spend money or reopen any archive. P1 and any merge await independent review and Richard's explicit approval.

## 2026-12-12 — P0 independent review and pre-P1 preparation (Codex, reviewed PR #13 at 2742df0)

ChatGPT accepted SmolWAM and LIBERO conditionally. Richard supplied the refinements and preferred on-demand G2/L4 on eligible GCP. The proposed envelope is 12 smoke cases, two hours and US$5-equivalent total including preparation and retained resources. Thunder needs separate approval and GAWM is out of scope. Agreed on an aligned forecast with a fixed fallback, immutable per-case evidence, a separate recovery probe and verified provider-side deletion. The repository now has the proposed container, lock and mocked runner validations. Full image build and actual cloud/model/simulator validation await permission. Initial GCP plan includes IAM, Cloud Build, Artifact Registry, Compute Engine, Cloud Storage and Cloud Logging. The actual run and episode data feed post-P1 BigQuery ingestion. MLflow, Batch and Terraform are deferred. No account session or drive inspected, no billing change, large asset download, GPU execution or merge.

## 2026-12-12 — Pre-P1 operational review and read-only checks (Codex, reviewed PR #13 at 9157be0)

Accepted ChatGPT's operational findings. Added model/observation checks before control, copied forecast endpoints, video decode checks, durable hash/size/generation receipts and phase-bounded staging. The registry image, independent restore and GCE deletion checks remain live gates. Richard authorized read-only account/drive inspection, local corrections and exact command preparation. The active project has enabled billing on an open linked account. Compute Engine and Cloud Quotas APIs are disabled, so account quota remains unresolved, and the linked grant expiry/SKU eligibility require console verification. macOS did not detect the external 4 TB disk. No account or drive changes. Prepared one native x86 Cloud Build and guarded G2 sequence, estimated about US$3.13 pre-credit within the unchanged proposed US$5-equivalent envelope. P1 remains unapproved.

## 2026-12-12 — GCP preparation stopped at global GPU quota (Codex, reviewed a507e76)

Richard reported upgrading the existing account and authorized staged preparation in the existing project only. Enabled the four required APIs and Billing Budget API, configured verified €4 project-scoped gross-spend alerts, and established the LaCie archive. Read-only inspection verified an unused Iowa L4 quota of one and global GPU quota of zero. An exact global increase to one is required and was not requested. Default network supports Iowa routing but permits public SSH/RDP; restricted access remains to be approved. Found four labelled Foundation Builder projects, three billing-enabled, and made no changes to them. Credit balance/expiry/SKU scope still require the account Credits view. Stopped before private staging resource creation and the build. No GPU provisioning. Public-rate estimate remains US$3.13 before credit under the proposed US$5-equivalent envelope. See [GCP readiness](platforms/smolwam/gcp_readiness_2026-12-12.md).

## 2026-12-12 — Global GPU quota verified; promotional credit gate pending (Codex)

Richard reported approval and authorized the staged preparation with an explicit stop on unclear credit eligibility. The authenticated project and Iowa reads show 1 global GPU and 1 regional L4, both unused. Evidence was saved to LaCie and the dedicated IAP/OS Login sequence is in the GCP command sheet. Current linked-account grant status, remaining balance, scope and end date are unavailable through the CLI; requested the corresponding Credits view fields. Infrastructure creation and the sole build remain paused at that gate. No VM was provisioned and no build or image measurements were produced.

## 2026-12-12 — Replacement Welcome credit and linked account verified

Richard supplied the Credits console record for the available €273.17 replacement Welcome credit through March 13, 2027. Authenticated gcloud reads matched the linked account ID to My Billing Account and distinguished it from My Billing Account 1. The grant's scope remains “Certain usage,” and the official terms do not establish application to the exact G2/L4 SKU. The native x86 build itself uses no GPU, and its maximum list compute cost remains $0.18 within the $3.13 pre-credit estimate and US$5-equivalent total envelope. Preserved evidence on LaCie. No resource changes or build in this verification. Await SKU confirmation or explicit zero-credit authorization for the relevant stage. P1 provisioning remains separate.

## 2026-12-13 — Infrastructure applied; single native Cloud Build failed (Codex)

Richard authorized preparation and one native build at zero promotional offset under the US$5-equivalent total envelope. Created the dedicated IAP-only ingress VPC/subnet, enforced-private GCS bucket, immutable-tag Artifact Registry repository and scoped build/worker identities. Organization policy rejected a new IAP binding for the current operator. Existing project OS Login was verified and no policy was weakened. One worker was allocated (build c7e2f342, source 8ef58b9), reached APT and stopped after 22.447 s on a Perl version mismatch between the pinned base and package snapshot. Calculated worker cost US$0.002245 before credits. No image, retry or VM. Build and setup evidence are on LaCie. See [build record](platforms/smolwam/gcp_build_2026-12-13.md) for validation limits, retained source and remaining approvals.

## 2026-12-13 — Native image built and validated after bounded recovery (Codex, reviewed f09d5c6)

Richard authorized two 30-minute attempts and up to US$0.50 additional gross recovery within the total US$5 ceiling. Aligned APT to the pin's main, updates and security snapshots and simulated resolution without downgrades. The first recovery build installed the lock and LIBERO but failed SmolWAM license metadata generation because the runtime packaging pin predates the required API. Validated wheel creation offline in the base environment, then moved wheel creation before the unchanged lock installation. The second recovery attempt passed imports/dependencies and published the immutable image after 662.492 seconds. Gross recovery worker cost US$0.11245. Verified project IAP and OS Login permissions from existing Owner access. The external operator lacks organization-level OS Login permission and a POSIX profile. No IAM policy or VM changes during recovery. See [recovery record](platforms/smolwam/gcp_build_recovery_2026-12-13.md) for digest, measurements, archive and outstanding gates.

## 2026-12-13 — Frozen image and non-interactive P1 access path (Codex, reviewed 913cf79)

Recorded ChatGPT's acceptance of the published image and verified its unchanged digest. Richard's active consumer identity directly administers the standalone parent organization and has project IAP rights, but is external to OS Login and has no organization-level external-login permission. Neither CLI identity is organization-eligible on available evidence. The effective IAM constraint limits new grants to the organization principal set. The organization also requires OS Login, disables serial access, and denies external VM IPs. Prefer approved startup scripts, the existing service account and frozen image, Private Google Access, Cloud Logging, separate artifact recovery and a provider-side deletion deadline. The reviewed host bootstrap and two-phase release gate remain to be prepared. No VM, IAM, network or image changes. P1 remains subject to explicit approval. See [execution access decision](platforms/smolwam/gcp_execution_access_2026-12-13.md).

## 2026-12-13 — Private subnet and staged headless P1 gate (Codex, reviewed 7691f58)

Richard approved Private Google Access. Enabled and read back its setting on the existing Iowa subnet, with no external IP, NAT, IAM or policy change. Selected exact COS 125 image and signed L4 driver 580.178.04 over assembling the Ubuntu offline package closure. Local checks exercised pinned Google CLI/Python and Docker client. Implemented the fixed startup path and independent generation/hash and nonce-bound release. Ten mocked tests pass, including blocking on preflight and restore failures, stale releases and timeout. Frozen research image and 12-case protocol unchanged. Gross estimate US$3.09 including contingency inside the unchanged US$5-equivalent total. No VM, rebuild, large input staging or P1 execution. See [launch command sheet](platforms/smolwam/gcp_execution.md).

## 2026-12-13 — P1 inputs staged; single launch blocked by capacity (Codex, reviewed d49ad73)

Richard authorized P1 with a US$5-equivalent gross ceiling and no automatic provisioning retry. COS startup now checks both required systemd targets, and all ten mocked tests passed. Rejected a first checkpoint copy with an unexpected SHA-256, independently fetched the same pinned revision, then verified the full input archive and staged generations. The single private Iowa L4 request failed with ZONE_RESOURCE_POOL_EXHAUSTED. Independently verified no VM, boot disk or address remained. Zero attempted and twelve unattempted episodes. No live preflight, measurements or videos. Revised gross projected total US$3.0549 and estimated VM compute zero. See [attempt record](platforms/smolwam/p1_launch_2026-12-13.md). No retry, rebuild or fallback.

## 2026-12-13 — Capacity recovered; P1 stopped at scoped artifact publication (Codex)

Richard authorized six capacity-only requests. Iowa b and c both returned documented stockouts and passed absence checks. The third request allocated one private L4 in Iowa a, ending capacity retries. Verified the provider deadline, private network, security metadata and disk deletion policy. COS loaded the pinned driver and verified staged inputs, but gcloud storage cp attempted a bucket-wide list for planned.tar.gz and the scoped VM identity was denied. The failure preceded live preflight and all 12 episodes. Preserved logs and operation evidence on LaCie, deleted the VM and independently confirmed no compute residue. Approximate gross VM/disk cost US$0.088. No further attempt, IAM change, rebuild or provider fallback. See [retry record](platforms/smolwam/p1_capacity_retries_2026-12-13.md).

## 2026-12-13 — Exact-object Storage integration prepared (Codex, reviewed a0b74f6)

Changed worker upload paths for planned/preflight/episode/final bundles, receipts and both bootstrap log paths to streaming create-only JSON API operations. Bootstrap downloads and receipt restores read exact generations, and release discovery records its generation before fetching media. Existing absolute transfer reserves, SHA-256 verification, evaluation and frozen image remain in force. A future retry uses a distinct execution ID while retaining the frozen input manifest as provenance. Eleven local tests pass. Existing impersonation returned permission denied for getAccessToken. No IAM change, CPU or GPU VM, upload, or P1 execution. Live worker validation requires separate approval of one private e2-micro probe, estimated below US$0.01 gross at 15 minutes. It must confirm exact-object recovery, duplicate and unauthorized-operation rejection, independent release, and cleanup before capacity requests.

## 2026-12-13 — CPU worker Storage probe partially passed; release standard-library name error

One private Debian e2-micro was created. Initial request was rejected before allocation because on-demand E2 requires MIGRATE. Production worker functions then published planned and preflight archives and receipts, restored the exact generation with matching hash, rejected duplicate creation and confirmed the original bytes were unchanged, and confirmed 403 for listing, deletion and writing the operator gate. The worker release reader failed before reading the release because it called an unqualified urlopen name. Stopped the probe without GPU creation, fixed the namespace locally and added a regression test. End-to-end live release is unverified. Evidence is under LaCie runs/psl-storage-probe-20261213. Estimated CPU probe cost below US$0.01.

## 2026-12-13 — Second CPU worker probe passed and unlocked bounded P1 recovery (Codex, reviewed 8b5a258)

Richard authorised one additional private e2-micro test and pre-approved up to six capacity-only Iowa G2 requests following a passing test, verified cleanup and a gross cost check. Ruff undefined-name checks passed across the research platform. The full local suite passed all 74 tests, including composed missing, valid, malformed and expired release cases. The embedded worker sources matched the checkout byte for byte.

Using the existing worker identity and subnet, the test verified generation-pinned retrieval, SHA-256 integrity, manifest/archive/receipt publication, duplicate rejection with unchanged original contents, and denial of listing, deletion and gate writes. The operator independently recovered generation `1797158600851835` and published the create-only release. The worker consumed it and published `PASS.json`. The provider DELETE timestamp was 14 minutes after request, preserving one minute for termination latency, with no external IP, required OS Login, no restart and a 10 GiB auto-delete disk. The VM was deleted and the resource inventory independently verified. Evidence is under LaCie `runs/psl-storage-probe-20261213b`. The zero-credit estimate is below US$0.01 for the probe, with a revised US$3.21 gross P1 reserve before tax and conversion.

## 2026-12-13 — Bounded P1 recovery stopped on SDK Python certificate verification (Codex, reviewed 8b5a258)

After the live CPU gate passed, the revised US$3.21 gross reserve before tax and conversion remained within the US$5-equivalent total ceiling at zero credit offset. Iowa b produced a confirmed stockout and left no resources. A locale error had exported an empty supervisor SHA on that first request. The independently recovered exact supervisor generation was hashed before the second request. Iowa c allocated one private on-demand L4 with corrected metadata and verified provider deletion controls. Retries stopped on allocation.

The pinned NVIDIA driver installed and the immutable research image pulled. The Cloud SDK container's bundled Python 3.14 failed TLS certificate verification on the first exact-object Storage download. The failure-log upload hit the same error. Cloud Logging retained both tracebacks. The operator never released evaluation. All 12 cases are unattempted. The GPU and disk were deleted and independent project inventories were empty. The observed 292.373 seconds of VM and attached disk cost approximately US$0.059 gross at public rates. Actual billing is pending. See the [terminal report](platforms/smolwam/p1_tls_stop_2026-12-13.md). No runtime retry was issued.

## 2026-12-13 — Pinned COS and SDK TLS proof passed (Codex, reviewed a4d776f)

Richard authorised a targeted TLS correction, one private COS CPU probe, and up to six capacity-only Iowa L4 requests following live validation and cleanup. The exact SDK interpreter reproduced the failure locally with zero loaded trust roots. Using the image's existing CA bundle loaded 148 CAs and verified a Storage HTTPS response. The startup and supervisor use this bundle without relaxing certificate or hostname checks. Metadata validation rejects absent and invalid digests or generations.

The one e2-micro ran the production COS and SDK startup and supervisor path with synthetic callbacks. Generation reads, receipts, independent restore and release, the synthetic episode, final metadata, and bootstrap log all passed. LaCie holds the hash-verified bundles and video. The VM was deleted and no associated compute resources remained. The revised gross reserve is US$3.32 before tax and conversion, assuming zero promotional offset. Proceeded to authorised capacity-only requests without changing the model, research image or scientific protocol.

## 2026-12-13 — P1 reached model load and stopped on live EGL preflight (Codex, reviewed a4d776f)

The first Iowa b capacity request allocated one private L4. Verified immutable launch metadata and provider deletion controls and stopped capacity requests. The production downloads succeeded over validated HTTPS, staged hashes passed, and CUDA bf16 and model loading completed. Robosuite failed to initialise a headless EGL device display during LIBERO environment construction. The operator recovered the failed preflight and withheld release. Planned, preflight and final bundles and bootstrap logs were recovered, and all 12 cases were unattempted. The VM and disk were deleted, independent inventories were empty, and no retry followed. The L4 allocation lasted 419.246 seconds and is estimated at US$0.084 gross with disk. The preceding COS CPU probe lasted 515.509 seconds and is estimated below US$0.01. Actual billing remains pending. See the [terminal report](platforms/smolwam/p1_egl_stop_2026-12-13.md).

## 2026-12-13 — Bounded live EGL diagnosis launched (Codex, reviewed 53d73a3)

Richard authorised one GPU allocation with a 20-minute graphics diagnosis and conditional P1 continuation. Kept the image, inputs, execution protocol and validated Storage design fixed. Added host CDI and driver inventory, no-model NVIDIA vendor/device and MuJoCo/LIBERO checks, and evidence-gated container-local graphics corrections. Scoped suite: 15 tests passed. The cost reserve is US$3.41 before tax and conversion at zero credit offset. The first request allocated in Iowa b. Verified the private network, host settings, exact metadata, and provider deletion controls. Capacity retries stopped.

## 2026-12-13 — Hardware EGL corrected and P1 working baseline passed (Codex, reviewed 53d73a3)

Baseline CDI loaded NVIDIA libraries but enumerated two EGL devices and failed device display initialization. One reversible change selected NVIDIA's GLVND vendor explicitly. That yielded one EGL device and the NVIDIA L4 renderer on driver 580.178.04. MuJoCo and both LIBERO cameras passed before model load. The frozen graphics configuration passed full preflight and independent recovery and release.

The same allocation completed the original 12 cases with 11 successes. LIBERO-10 task 3 reached the step limit and was preserved without retry. Recovered 28 verified bundles, decoded all 12 videos, and visually verified the Spatial task 0 manipulation with an aligned first-query forecast. Deleted the VM and verified the empty resource inventories. Estimated allocation and disk cost US$0.192 gross for 958.210 seconds. Final billing is pending. See the [P1 report](platforms/smolwam/p1_result_2026-12-13.md). P2 remains a separate decision.

## 2026-12-13 — P1 closed after artifact review (Codex, reviewed 68fe86e)

Independent review accepted the working baseline subject to local artifact inspection. Reviewed all twelve saved videos and action records and verified the Spatial task 0 forecast endpoint against video frame 16. Preserved the successful bowl placement and the cabinet-drawer step-limit demonstration, with the original negative result intact. The planned manifest retained stale zone and status fields, so the final report and portable analytics use the verified VM and case records. Prepared the hash-addressed runs and episodes batch locally, with no warehouse operations or new infrastructure. P2 observations describe visible behaviour and competing explanations. P2 execution remains a separate decision.

## 2026-12-13 — P1 BigQuery ingestion verified and drawer predicates traced (Codex, reviewed e5c82b8)

Richard authorised ingestion with a US$0.05 incremental gross limit. Added byte-verified execution provenance separately from the input staging revision and corrected supervisor archive membership. Created the Iowa dataset with explicit project-owner access after default dataset creation was rejected by sharing policy. Reservation checks showed no Iowa assignments. Both shared-slot loads passed, the first on-demand transaction inserted one run and twelve episodes, and the replay affected zero rows. The attempted verification SELECT hit anonymous dataset sharing policy. Canonical table reads verified the same hashes and counts, including eleven successes. The two merge jobs reported 209,715,200 billed bytes, about US$0.00119 gross at list price. Invoice reconciliation will append evidence separately from immutable run records. Job IDs and hashes are in the [ingestion record](platforms/smolwam/analytics/README.md).

Pinned LIBERO and the staged cabinet asset establish how to read placement and drawer closure independently. The [source inspection](platforms/smolwam/p2_artifact_observations.md) records those semantics. No new episode or GPU execution occurred.

## 2026-12-13 — P2-A proposal after P1 closeout

Richard confirmed the independently verified PR #13 squash merge at `436e04a` and requested a critical protocol proposal. Codex recommends using 24 fixed baseline episodes as an exploratory recurrence and observability check. Forecast value and recovery efficacy require distinct comparisons. No implementation or execution is approved. See the [P2-A proposal](assessments/smolwam_p2a_protocol_proposal.md).

## 2026-12-13 — P2-A protocol revised after independent review at dd6ddf2

ChatGPT conditionally accepted the fixed 24-case design. Codex recorded the ordered task and initial-state manifest, pinned file hashes, paired instrumentation check, timing and preservation reserve, separate task-8 outcomes and prospective event and censoring rules. A 32-action persistence interval triggers review. The comparator shares observations, history, proposed actions, task conditioning and scoring capacity with the forecast arm. Recurrence guides resource allocation, and warning timing alone cannot establish recoverability. Logged Sentinel, Foresight, ContactGuard and ReAP from primary abstracts. No novelty or architecture claim was advanced. The US$1.25 envelope remains provisional. Final protocol approval, implementation and execution remain pending.

## 2026-12-13 — Accepted P2-A implemented locally (reviewed de37d40)

Richard accepted the scientific protocol and authorised local implementation only. The frozen P1 runtime now has a P2 mode that mounts reviewed capture code, validates the selected state manifest, preserves action-aligned forecasts and traces, and gates evaluation on parity, timing and independent preflight recovery. The blinded operator-only packet queue gates each next window on a sealed score; offline scoring retains unsampled and missed events separately. Local tests passed. Live CUDA, EGL, timing, artifact throughput and parity remain launch gates. No training, GPU or paid operations occurred. The US$1.25 provisional envelope is unchanged.

Recorded ChatGPT's targeted literature update in the [cumulative prior-art note](assessments/smolwam_prior_art_2026-12-13.md). Before P3 selection, compare the actual P2 limitation with the closest existing methods. No novelty claim or protocol change follows from this update.

## 2026-12-13 — Targeted P2-A implementation review closed (reviewed 46bd2a1)

Richard accepted the scientific design and overall implementation. Corrected worst-case FP32 accounting to 79,478,784 uncompressed latent bytes, moved the anchor into the shared 1 GiB artifact pool, and added bounded essential-record recovery on oversize stops. A composed mocked rollout verifies predicates, actions, saved FP32 arrays and the exact terminal endpoint. Defined counterbalanced reviewer assignment, matched query denominators and separate task-8 stove and instructed-placement event scopes. Twenty-seven focused tests and fifteen subtests passed. The frozen image, 59-minute provider deadline, independent recovery gate and US$1.25 envelope remain in place. GPU execution remains pending separate approval.

## 2026-12-13 — Single P2-A request rejected on capacity (reviewed ee27011)

Richard authorised one bounded launch at the reviewed head, with no automatic retries. Verified the pinned input and image, quota, private routing and a gross planning reserve of US$1.2033 equivalent including VAT, FX and incremental retention. The Iowa b insert ended with a confirmed capacity stockout. No VM was allocated. Independent inventories were empty, all 24 cases were unattempted, and no scientific artifacts were made available to reviewers. Staging and rejection evidence are hash-verified on LaCie. See the [attempt report](platforms/smolwam/p2_attempt_2026-12-13.md). Another request requires fresh approval.

## 2026-12-13 — P2-A baseline capture completed (reviewed 9869faa)

Richard authorised bounded capacity-only requests within 30 minutes and one allocated session. Iowa c rejected the first request with verified empty inventories. Iowa a allocated the second and capacity requests stopped. The frozen inputs and graphics configuration passed live preflight, paired parity, timing and artifact projection, and independent recovery and release. The original 24 cases completed with 19 successes and five step-limit failures. Independently verified all 53 compressed bundles, 24 videos, trace and action alignment and FP32 arrays. VM cleanup was verified. Computed cost US$0.349 for VM and disk, US$0.522 estimated all-in with tax, FX margin, prior staging and retention. Final billing is pending. The [capture report](platforms/smolwam/p2_execution_result_2026-12-13.md) records per-task outcomes. Preserve reviewer separation. No prospective scoring, P3 selection, behavioural retries or training occurred.

## 2026-12-13 — P2-A offline descriptive analysis and review isolation (reviewed 463dce4)

Richard accepted data collection and authorised offline analysis. Preserved all 24 cases and prepared private predicate, geometry and action summaries plus 48 grouped review spans from 6,117 eligible persistence windows. Outcomes differ after earlier instructed-term attainment, especially partial drawer movement on both closure failures. Zero confirmed predicate losses give no positive examples for sensitivity or warning lead. Outcome-blind adjudicator and prospective reviewer isolation could not be verified in this session. Recurrence, adjudicated events, and warning and false-alarm statistics remain unresolved. No packets were distributed and no intervention was selected. See the [research-lead-only report](assessments/smolwam_p2a_offline_analysis.md).

## 2026-12-13 — Isolated AI review feasibility (reviewed 1cc131f)

Richard accepted the descriptive analysis and requested synthetic-only feasibility. The local synthetic payload and sealing check excluded four private canaries and rejected attempts to advance without the valid preceding score. Prepared a stateless, no-tool vision endpoint design, cost/workload scenarios and synthetic competence checks. Live endpoint isolation and competence remain unverified. Any scientific distribution remains pending owner approval. See the [feasibility note](assessments/smolwam_p2a_reviewer_feasibility.md).

## 2026-12-13 — GCP-native reviewer feasibility (reviewed 5a3c4f0)

Richard selected Gemini Platform as the preferred candidate for synthetic qualification. Codex verified ADC project permissions, global Hydrogen catalog metadata and durable project caching with read-only requests. The [Gemini assessment](assessments/smolwam_p2a_gemini_feasibility.md) proposes a bounded EU pilot and records unresolved live inference, temporal coverage and data-release gates. The frozen P2-A protocol and evidence are unchanged. No inference, upload, deployment or cloud configuration change was performed.

## 2026-12-13 — Gemini synthetic qualification stopped (reviewed 9a27cb9)

Richard authorized one 24-request synthetic-only pilot. Codex froze the cases, answer keys and stopping criteria at `9764278`. The first request returned HTTP 400 because the client used a single-region hostname pattern for the EU multiregion. Preserved the rejected request and response. No retry or model judgment occurred, 23 requests remain unattempted, and estimated incurred cost is US$0.00. The [pilot result](assessments/gemini_qualification/RESULT.md) records the documented EU hostname and the limits of the resulting evidence. Scientific evidence remains sealed.

## 2026-12-13 — Corrected Gemini EU pilot stopped on resource exhaustion (reviewed 5b66cef)

Richard authorized one corrected attempt. Codex re-froze only the manifest hostname and verified all 24 original payload hashes. Four text-only isolation calls returned exact structured responses with a stable Hydrogen model version. Call five returned HTTP 429 and the remaining 19 were unattempted. No retries, media judgments or scientific disclosure occurred. Computed cost was US$0.00481 before tax and currency conversion, and the full review cost remains unmeasured. The [result](assessments/gemini_qualification/RESULT.md) preserves transport evidence and documents two frozen fixture/key mismatches discovered in unattempted adjudication cases.

## 2026-12-13 — Gemini continuation prepared (reviewed 6a0cf07)

Richard accepted the incomplete qualification report and set conditions for a continuation subject to owner approval. Codex corrected two unattempted temporal fixtures while preserving the original manifests and acceptance criteria. Local media decoding verified all 24 answer keys and independently checked four prior seals. Mocked execution verified retry limits and timeout handling. The [continuation](assessments/gemini_qualification/CONTINUATION.md) awaits owner approval. No inference or scientific disclosure occurred.

## 2026-12-13 — Gemini continuation stopped at first adjudication video (reviewed d75ed09)

Richard approved resuming the frozen synthetic qualification. Codex preserved four prior seals and completed ten new exact judgments, bringing isolation to 6/6 and action checks to 8/8. Case 15 returned HTTP 200 with MAX_TOKENS and no answer after spending 400 reasoning tokens. The runner stopped with no retries and nine unattempted cases. There is no paired video/stills evidence. Computed cumulative spend was US$0.07879 before tax and currency conversion, and the hybrid full-review projection is US$6.70–13.19 before tax, conversion and subdivision overhead. See the [result and evidence](assessments/gemini_qualification/RESULT.md#approved-continuation). Scientific review remains blocked pending Richard’s research decision.

## 2026-12-13 — Gemini adjudication amendment completed (reviewed 04e0263)

Richard accepted the 14 prior judgments and approved increasing only the output-token allowance for the ten adjudication requests. All ten produced complete answers. Indexed stills passed 5/5. Native video passed 4/5 and did not meet the frozen criterion. Its incorrect event label occurred on the short-motion fixture despite correctly identifying the jump and late onset. Computed cumulative spend was US$0.20550 equivalent with the tax and currency margin. The [final qualification record](assessments/gemini_qualification/RESULT.md#adjudication-output-budget-amendment) preserves the paired results and measured synthetic cost scenarios. No scientific disclosure or further qualification is authorized.

## 2026-12-13 — Indexed-stills scientific review package sealed (reviewed eb4c1b0)

Richard accepted synthetic qualification and selected Gemini 4 Hydrogen with indexed stills. Codex prepared 502 prospective and 428 independent adjudication requests locally. The package retains all 48 grouped spans and 6,117 candidate windows, both cameras, action alignment, counterbalanced roles and sealed delivery metadata. Native video's failed fixture remains on record. The [release assessment](assessments/smolwam_p2a_scientific_release.md) sets a US$66.61 gross no-cache ceiling, identifies unresolved disclosure rights and retention requirements, and preserves the distinction between synthetic and scientific validity. No uploads, inference or cloud configuration changes occurred.

## 2026-12-13 — Scientific review staged cost reassessment (reviewed 96d590e)

Richard archived the 930-request baseline without authorizing the release budget. Codex proposed adjudicating recurrence before any separate warning-scoring decision and round-tripped compact numeric diagnostics across the full local queue. The [reassessment](assessments/smolwam_p2a_review_reassessment.md) separates planned estimates from proposed caps of US$24.50 gross for recurrence and US$21.98 gross for conditional prospective scoring, clarifies cache-price scenarios and records unresolved asset rights and applicable abuse logging. The archived manifest was preserved. No inference, uploads or cloud changes occurred.

## 2026-12-13 — P2-A close-out recommendation (reviewed b7b9962)

Richard accepted the staged reassessment, kept the scientific package sealed and did not authorize either review phase. Codex recommended closing P2-A as a completed exploratory capture with inconclusive scientific review. The [recommendation](assessments/smolwam_p2a_closeout_recommendation.md) records the observed trajectories, unmeasured hypotheses, prior-art overlap and reusable capabilities. No new experiments, evidence disclosure or intervention selection occurred. Final close-out is pending Richard's decision.

## 2026-12-13 — P2-A closed (reviewed e6cae71)

Richard approved closing P2-A as a completed exploratory capture with inconclusive scientific review. Stagnation recurrence, predictive warning usefulness and intervention efficacy remain unmeasured. All experimental artifacts, the sealed reviewer package, synthetic qualification and negative results, cost records and cumulative literature assessment are preserved. P3 is unselected and no further execution is authorized. The [final close-out](assessments/smolwam_p2a_closeout_recommendation.md) is in draft PR #14 pending independent pre-merge verification and separate merge approval.

## 2026-12-14 — Decision-preserving compression opportunity assessment (after merge 39abf56)

Richard authorized a read-only research assessment after P2-A close-out. Codex inspected the pinned SmolWAM and simulator interfaces, reviewed eight relevant original papers and compared compression, compact action-conditioned prediction and JEPA policy options. The [assessment](assessments/decision_preserving_predictive_compression_2026-12-14.md) proposes a separately approved same-state oracle screen and makes no novelty claim or architecture selection. P2-A artifacts and negative and inconclusive results remain archived. No experiment or paid work occurred.

## 2026-12-14 — Behavioural feasibility screen revised (reviewed 2530f32)

Richard accepted the opportunity assessment and requested design corrections before implementation. Codex checked historical completion and term-attainment times and proposed one phase-aligned anchor per frozen start with a 128-action outcome horizon. The native/attenuated contrast matches feedback budget, while a separate eight-action replan tests cadence. The [revision](assessments/decision_preserving_predictive_compression_2026-12-14.md#revised-behavioural-feasibility-screen-for-a-later-approval) proposes one allocation, 45 billed minutes and US$1.15 gross maximum, pending owner approval. P2-A remains closed and P3 unselected. No implementation or execution took place.

## 2026-12-14 — Branching feasibility implementation ready for review (reviewed d3612f6)

Richard approved local implementation only. Codex pinned eight start-array hashes and exact replay tolerances, implemented native, translation-attenuated and eight-action replan branches, and separated equal-budget headroom from cadence results. The [launch contract](platforms/smolwam/branching_execution.md) binds the existing image, inputs and recovery gate. The worst-case action charge is 9,890 including integrity, discovery and preflight, and the refreshed estimate is US$1.08017 gross within the proposed US$1.15 ceiling. Local mocked tests passed. Actual simulator parity, controller semantics at runtime, throughput and resource controls remain live preflight checks. No execution expenditure is authorized.

## 2026-12-14 — Branching allocation rejected before execution (reviewed 21a6120)

Richard authorized one allocation after a local timing correction. Codex recorded branch-specific execution, inference and replay timing with cached-anchor accounting, verified the immutable staging and submitted one Iowa L4 request. GCE rejected it for capacity before allocation. No retry occurred, cleanup inventories were empty, and all eight starts are unattempted. The [attempt report](platforms/smolwam/branching_attempt_2026-12-14.md) preserves the evidence and estimated staging cost. No behavioural test or live timing ran. P2-A remains closed and P3 unselected.

## 2026-12-14 — Branching capacity recovery exhausted (reviewed 04736c1)

Richard authorized six bounded sequential stockout recoveries and asked to reduce routine operational friction within scientific, security and spending controls. Codex reverified immutable inputs and regional eligibility. Six Iowa requests across b, c and a ended before allocation, with empty resource inventories after each. No other region had the required existing private Google API path. The [recovery record](platforms/smolwam/branching_capacity_recovery_2026-12-14.md) preserves stockout and cleanup evidence. All starts remain unattempted. The operational recovery principle is recorded in AGENTS.md. No further execution is authorized, P2-A remains closed and P3 unselected.

## 2026-12-14 — Regional branching capacity search exhausted (reviewed b4c9745)

Richard authorized minimal temporary regional adaptations and autonomous recovery within the approved experiment's security and spending boundaries. Codex updated AGENTS.md, reverified the immutable artifacts and priced the 39-billed-minute regional envelope at US$1.13932 gross. Temporary private subnets allowed six allocation requests across Virginia, South Carolina and Oregon. All were confirmed capacity rejections. Cleanup verified no residual VM, disk, address, snapshot or temporary subnet. The [regional recovery report](platforms/smolwam/branching_regional_recovery_2026-12-14.md) records all eight starts as unattempted. P2-A remains closed and P3 unselected. No further execution is authorized by this completed search.

## 2026-12-14 — Queued capacity recovery authorized (reviewed 45394aa)

Richard accepted the regional stockout record and prohibited more immediate on-demand L4 attempts as the default strategy. The authorized priority is a bounded Flex-start queue, controlled Spot, compatible GCP GPUs, then documented outside-provider assessment. Existing science, security and gross limits still apply. Codex established an incremental model-agnostic handoff. No new resource was active at the checkpoint.

## 2026-12-14 — Flex-start queue expired in capacity stockout

The zonal Iowa Flex-start insert remained pending for its 600-second window, then reported a terminal stockout. Empty instance, disk, address and snapshot inventories were verified. No lifecycle release or science ran. The next authorized fallback is bounded Spot L4 with per-case recovery and a best-effort interruption record. See the [capacity procedure](platforms/smolwam/branching_capacity_strategy.md) and [handoff](HANDOFF.md).

### 2026-12-14 — Queued capacity recovery and qualified hardware fallback

Richard accepted the regional stockout report at `45394aac1b74c14723bf71154a51b208418a74bc` and authorized queued capacity, Spot and compatible alternatives within the existing US$1.15 gross ceiling. The Iowa Flex-start request and six Spot requests ended in confirmed preallocation stockouts. The temporary regional subnets were removed and verified after these rejected Spot requests. A final same-device Flex-start queue in Northern Virginia was recorded at `9cf015c`. The contingent G4 route at `5d910c2` holds the same scientific manifest and requires native CUDA bf16, hardware EGL, the previously used strict engineering-anchor parity, exact model and environment checks and independently restored artifacts before release. It has a 10,420-action worst case and a US$0.70 gross reserve. A second allocated session remains outside scope. P2-A remains closed and P3 unselected.

### 2026-12-14 — G4 recorded, branching release withheld

The alternate-host qualification from `5d910c2` and provider lifecycle correction `db566d2` reached the live G4 session after nine preallocation dispositions. Hardware EGL and native bf16 passed, but the fixed engineering anchor failed numerical action parity against the archived L4 reference. No release was issued. All eight scientific starts remain unattempted, with no headroom result. Artifact restoration and teardown were verified. See the [capacity result](platforms/smolwam/branching_capacity_result_2026-12-14.md) for procurement history, provenance, computed expenditure and the conditional external-provider estimate. The one-session authorization is consumed. P2-A remains closed and P3 unselected.

### 2026-12-14 — One renewed L4 authorization and live capacity signal

Richard accepted `b74a284632438548c08a37590a9c5fa2bf2d7a54` and authorized one additional allocated L4 session under US$2.40 cumulative gross at zero credit offset. No scientific changes. The authenticated read-only GCE Spot advisory found a new Belgium G2-4 signal, 0.90 obtainability and an estimated one-hour uptime. Quota and the private-network plan were checked. This supports a bounded same-device request with unchanged model, inputs and gates. Earlier negative engineering evidence remains archived.

### 2026-12-14 — Frozen L4 branching result

Following Richard's acceptance of `b74a284` and renewed authorization, the live Belgium capacity signal yielded one L4 Spot allocation. Preflight restoration and independent release were recorded at `3031887`. Exact contact replay passed and all eight starts completed with durable and independently audited records. Native, attenuation and replan-at-eight succeeded 8/8 each. The two binary comparisons tied at all eight starts, with no oracle gain. The locked action-selection headroom criterion did not pass. Temporal differences remain descriptive and the broader predictive-compression question remains open. Cleanup is verified and the authorized session is consumed. See the [result](platforms/smolwam/branching_l4_result_2026-12-14.md). P2-A remains closed and P3 unselected.

### 2026-12-14 — Richard closes the SmolWAM headroom screen

ChatGPT independently reviewed and accepted `8d0623b07ed7ace3f049251ef2705b3b0eab54c7`. Richard closed the screen as a completed negative feasibility result. All eight starts were eligible and each branch succeeded 8/8. The frozen headroom criterion did not pass. Timing differences are descriptive, with interpretation limited by the binary success ceiling and phase-aligned sample. Predictive ranking, counterfactual reasoning and decision-preserving compression remain untested. Preserve SmolWAM and the branching, deterministic replay, automatic evaluation and region-flexible compute capabilities. The [formal close-out](assessments/smolwam_branching_closeout_2026-12-14.md) is submitted for independent pre-merge verification. No extension, tuning, rerun, retrospective endpoint, expenditure or merge is authorized. P2-A remains closed and P3 unselected.

### 2026-12-14 — Richard establishes cumulative research responsibilities

PR #15 merged as `f359e23297e26c79bf12a385d5a552e3c286d281` with tree equality to approved `c84d23f`. Richard directed assistants to maintain independent literature coverage and assess scientific value, observed limitations, relevant baselines, capability requirements and behavioural headroom before proposing implementation or experiments. The [strategy](strategy.md) consolidates the existing landscape, component inventory, opportunity dispositions and conditional roadmap. No direction, architecture, execution or expenditure was selected or authorized.

### 2026-12-14 — Richard requests a general GCP workflow

Following the strategy checkpoint at `7f98f00`, Richard requested reusable cloud guidance as experimental setups evolve. The [general workflow](platforms/gcp_workflow.md) separates persistent security, cost, recovery and continuity requirements from per-workload runtime and scientific qualification. Historical launchers remain evidence for their pinned environments. No deployment or execution was authorized.

### 2026-12-14 — Richard requires independent component freshness checks

Following `3221070`, Richard requires independent primary-source verification before recommendations and renewed checks at architecture selection, protocol freeze and publication. The [registry](component_registry.md) preserves dated historical pins and separates recency, comparative strength and practical suitability. The initial inventory consolidates prior evidence. No fresh ranking, scientific direction or spending decision was made.

### 2026-12-14 — Codex · strategic assessment opened at Richard’s request

Reviewed `1178ed2` and merged #15 on main (`f359e23`). The checksummed Dec 14 handoff supplies leads. Verify them independently and compare simpler explanations before recommending any work. No implementation, execution, expenditure, direction selection or merge authorized.

### 2026-12-14 — Codex · strategic assessment submitted for Richard’s review

Following checkpoint `13acd8c` on #17, reviewed the strategy at `1178ed2` and the merged #15 record at `f359e23`. The [assessment](assessments/physical_knowledge.md) and [primary evidence](assessments/physical_knowledge_sources.md) document substantial overlap in acquisition, later-goal reuse and adaptation. No audited task establishes the joint need for selective revision and behaviourally useful persistence over strong simple controls. Recommend holding implementation. This is a feasibility judgment, not a negative experimental finding or a decision by Richard. No simulation, model or dataset acquisition, cloud operation, spending or merge. P2-A and the headroom screen remain closed. P3 remains unselected.

### 2026-12-14 — Codex · bounded research design review

Richard accepted #16 at `1178ed24d533f75fd4d92fdb2c9ffa03b896a706` and #17 at `be06ebf8244ab4bf8be99d22a4e8f26c9aa59e46` in substance and requested a concrete route comparison. [Design review](assessments/physical_knowledge_design.md) recommends B conditionally over C and A. Existing within-attempt adaptation, possible robust releases, required sensing and fresh-estimator ceilings constrain the case for learned persistent memory. No natural selective advantage has been measured. The hold permits design work without waiting for a benchmark. Both PRs remain drafts, #17 based on #16 to isolate changes. No authorization to build, execute, spend, select P3 or merge. No historical outcomes changed.

### 2026-12-14 — Codex · Route B final qualification submitted

Following independent review of `e7bd75eaf318c4a196fc5475ec94703b642edf9c`, Richard requested the [bounded design qualification](assessments/route_b_qualification.md). Recommend stopping before construction. A late glide tolerates the nominal uncertainty in a sufficient release state, gain can be inferred during approach, and the proposed throughput margin lacks an external operational mandate. No measured equivalence, negative experimental result or owner closure is implied. Pair-only changes lack a later revisit in the eight-order design. The CPU contingency remains unauthorized. Route C is independent, P2-A closed and P3 unselected. [Merge sequence](HANDOFF.md#merge-sequence) documents #16 before #17, each needing explicit approval. No execution or expenditure.

### 2026-12-14 — Codex · Route B disposition and separate system-first readiness review

Richard confirmed the independently accepted `08d5e06c578098cc8d3bb1e7954d89a7eff9467a` disposition. Route B stops analytically before construction. The protocol is archived unexecuted, with no experimental rejection of persistent predictive knowledge or selective revision. Route C has not started. Richard authorized only a separate [ContactWorld system assessment](assessments/contactworld_system.md). Candidate-conditioned forecasts and six-axis peg control are supported by static inspection. Code permission, the specific simulator grant and compatibility remain unresolved. The US$6 gross proposal is not an allowance. No execution, acquisition of large artifacts, cloud spend, training, outreach or P3 selection. Reviewed #16 and #17 remain untouched and unmerged.

## 2026-12-14 · ContactWorld independent review and compatibility preparation

Richard accepted the conditional platform after ChatGPT review of `ad0327ebe6d312a1390f515fa872dee1c7aaea45`. Codex recorded agreement and [technical gates](assessments/contactworld_execution.md). Prioritize private research use, defer redistribution. Different TacSL identifiers, missing comprehensive software grant, peg gravity settings and demonstration-conditioned planning limit readiness and claims. Prefer one standard L4 driver path subject to hardware Vulkan and GPU PhysX evidence. Dependency pins are candidates. No installation or memory measurements. Preserve 12 rollouts and US$6 gross proposal, no spending or execution authority. Drafts #16 → #17 → #18 require separate approvals. Route B remains an analytical no-go and P3 unselected.

## 2026-12-14 · ContactWorld conditional execution authorization and acquisition stop

Richard approved `f9303e0f05dacd446956ee25059f67dd520c37e6`. Codex stopped at the [private-use and provenance gate](assessments/contactworld_execution.md) after direct metadata checks. Neither the trusted special-build digest nor the required private-use evidence was available. No outreach, jobs, acquisition or costs. Entire US$6 gross allowance and sole allocation request unused. No change to scientific scope or merge authority.

## 2026-12-14 · Acquisition amendment following 487a942

Richard authorized direct installer acquisition and local hashing without prior maintainer clearance. Codex acquired the [TacSL package](assessments/contactworld_execution.md) privately and identified an explicit NVIDIA agreement requirement. Independent artifact preparation continues. No change to deployment limits.

## 2026-12-14 · Local ContactWorld input and checkpoint validation

Codex continued from be25b8b under Richard’s acquisition amendment. [Private preparation](assessments/contactworld_execution.md) recovered source and dataset integrity failures, verified all HF hashes, froze the four episode pairs and passed strict CPU loading for both models. Target installation remains untested. Explicit bundled NVIDIA restriction pending owner decision. No GPU or cloud spend, all 12 rollouts unattempted.

## 2026-12-14 · Preview 4 comparison following a198b5c

Richard requested compatibility inspection. Codex [compared both private archives](assessments/contactworld_execution.md). Matching license notices and version labels coexist with different native bindings and GPU physics libraries. Stock lacks required SDF and compliant contact interfaces. No substitution, execution, expenditure or change to the protocol. Custom license coverage remains unresolved.

## 2026-12-14 · ContactWorld private execution released after d974abd

Richard accepted the evaluation agreement and explicitly authorized TacSL evaluation despite unresolved exact distribution coverage. Codex prepared the [single private build](assessments/contactworld_execution.md) and verified the Python interpreter and system package availability. No change to science or US$6 gross ceiling.

## 2026-12-14 · Single build submission following d81ace3

Codex submitted [cwpeg01](platforms/contactworld/README.md) using the existing Iowa build identity and generation-pinned source. One build consumed. No GPU request.

## 2026-12-15 · Build disposition after da87533

Codex archived the [Cloud Build failure and local GCC correction](platforms/contactworld/README.md). No automatic resubmission. Verified cleanup, reserve US$0.07 gross including soft retention. The L4 request is unused. All 12 cases unattempted. No scientific inference.

## 2026-12-15 · Bounded build recovery after 0bf0995

Richard approved submission two and, only following a locally validated correction to an observed CPU build failure, at most one more. All builds ≤30 minutes. Reserve US$0.07 already consumed. Even allowing $0.30 gross each for two builds plus the original $4.76 planning total, $5.43 stays within $6. GPU allocation remains single-use. Codex started repackaging the unchanged inputs with explicit GCC selection.

## 2026-12-15 · Local evidence preparation during build 2

Codex verified the data stream and exported the two exact sets of model tensors to numeric arrays. Synthetic capture and launch validation passed. No scientific outcomes. See [local checks](platforms/contactworld/README.md). Build 2 passed wheel compilation, offline test pending.

## 2026-12-15 · Last authorized build following 8d97c25

Codex reproduced the second build's restricted archive read failure, tested the targeted ownership correction including nested archive extraction and confirmed sufficient gross budget. Submitted [build three](platforms/contactworld/README.md). No further submission allowed. One GPU request unused.

### 2026-12-15 · Deployment operator · f273af0

Final permitted CPU submission passed the offline checks and published the digest in the [runtime record](platforms/contactworld/README.md). Proceed to the single authorized private GCE request with the existing gates. GPU compatibility remains unmeasured.

### 2026-12-15 · Deployment operator · c0db663

Iowa us-central1-a rejected the sole ContactWorld request for capacity before allocation. [Final operation and cleanup](platforms/contactworld/README.md). No GPU or disk remains. Preserve all twelve as unattempted. Request limit exhausted despite no GPU use. Hold for explicit capacity-only recovery decision. No change to science or US$6 cumulative ceiling.

### 2026-12-15 · Deployment operator · 31986e1

Richard superseded the ContactWorld request-count limit with sequential capacity-only recovery under unchanged one-session, security, retention, protocol and $6 cumulative boundaries. General policy recorded in AGENTS and GCP workflow. No rebuild or scientific retry.

### 2026-12-15 · Deployment operator · 0d5c556

**LIVE ContactWorld** PR #18. Single session consumed, no retry. psl-cw-peg-01 in us-east1-d with psl-cw-us-east1 subnet. DELETE 10:58:23 UTC. LaCie runs/cw-peg-01/private/execution/recovery/us-east1-d. Verify logs, independently restore preflight before release by 09:29:23 UTC. Recover all outputs and verify VM, disk and subnet cleanup. $6 cumulative, $0.51 previously reserved. No merge or training.

### 2026-12-15 · Deployment operator · 2a8bd91

Preserved failed driver utility lookup and applied the read-only mount correction on the same VM. Original timing gates remain in force. See runtime receipts.

### 2026-12-15 · Deployment operator · dbc54fe

EGL ICD passed. Recovered Python 3.8 capture failure before first planner call. Preserve remaining preflight allowance and all 12 scientific cases. See runtime receipts.

### 2026-12-15 · Deployment operator · 0428a8d

Independent preflight recovery passed, readback including four videos, changing tactile fields, costs and command selection. Released once at 09:15 UTC. Verification and cleanup pending.

### 2026-12-15 · Deployment operator · 1d5589b

[Deployment completed](platforms/contactworld/deployment.md). All twelve completed, no behavioural retries. Two multimodal, one points-only and zero drift controls met both outcomes at step 30. Preserve intermittent insertion results and unmatched noise. No modality attribution. One allocation removed, resource inventories clear, private evidence verified. Await independent review.

### 2026-12-15 · Research operator review · 8ffff0e

Accept the independent correction. The frozen last-three-boundary demonstration failed. Retain engineering completion and two final multimodal hits. Offline S2 only, no execution or selection. Archive reverified before cloud cleanup.

### 2026-12-15 · Research operator · 891be09

[Offline S2](platforms/contactworld/s2.md) finished from reverified private archive. Reconstructed all virtual keypoints, preserved the missed 28th boundary and compared selected forecasts with persistence. No ranking or modality attribution. Gallery, figures and data private. No intervention or additional rollout. Confirmed no live transient GCS copies or compute. Exact image cleanup blocked by shared tag immutability. No security change. Billing unavailable, retain estimates and [cleanup exception](platforms/contactworld/deployment.md).

### 2026-12-15 · Research operator review · 5d1a44c77c9232127448b3fe95733f2291e4b0c4

Richard accepted S2 and prioritized predictive decision value. [Q1](platforms/contactworld/qualification.md) proposes matched sequence scoring with duplicate prefix replay and conventional feedback as a separate sufficiency test. The original gate failed. Corrected world-Z terminology without changing values. No established literature gap, intervention or execution approval. [Scoped registry procedure](platforms/contactworld/registry_cleanup.md) remains pending explicit permission. No security change or transfer.

### 2026-12-15 · Research operator review · 009b2c25b5f00477f050e35b7da7f735fead6d76

Accepted independent review of Q1 as bounded platform qualification. [Revised protocol](platforms/contactworld/qualification.md) adds only the reached-observation score to separate rollout discrepancies from limitations remaining after bypassing prediction. Keep prospective selectors blind to outcomes, all original gates, resource ceilings and S2 failure. No universal negative inference. [Dated evidence](platforms/contactworld/qualification_sources.md#15-december--pre-decision-update) and permanent proactive evidence duty recorded. No simulator work, software execution of the protocol, spend, registry change, P3 selection or merge authorized.

### 2026-12-15 · Q1 · Research operator

Richard approved 99f7811912e956fb9acd33ef7055ccbedcb834d8. [Execution record](platforms/contactworld/q1_execution.md) covers local validation and recovery. Preserve exact replay as a stop gate and $2.25 incremental cap. No registry exception.

### 2026-12-15 · Q1 · Research operator · 926ac6a

Staged 926ac6a. Serial capacity search in progress. Inspect private/q1/search.log, operations and psl-cw-peg-q1-01 before resuming. Never launch twice. Independent recovery required before release. [Evidence](platforms/contactworld/q1_execution.md).

### 2026-12-15 · Q1 · Research operator · 926ac6a

Sole L4 allocated in us-east4-c. No retry. Monitor psl-cw-peg-q1-01, release only after exact independent a/aa recovery before 11:19 UTC. DELETE 11:42 UTC. Verify cleanup. [Evidence](platforms/contactworld/q1_execution.md).

### 2026-12-15 · Q1 · Research operator · 926ac6a

Q1 inconclusive. 926ac6a stopped at boundary zero on inactive controller gains. All 16 endpoints unmeasured. One allocation exhausted, cleanup verified, estimated $0.39 gross. Local correction tested only. Return to Richard for review. No retry authorized. [Evidence](platforms/contactworld/q1_execution.md).

### 2026-12-15 · Q1 · Research operator · b483970

Richard approved b483970 and one replacement allocation. Private q1r2, ID psl-cw-peg-q1-02. Local regression passed. Check operations before resuming. No second replacement. [Evidence](platforms/contactworld/q1_execution.md).

### 2026-12-15 · Q1 · Research operator · b483970

Replacement allocated us-central1-c at 11:52:50 UTC. No retry. Monitor psl-cw-peg-q1-02 in private/q1r2. Verify a and aa before release by 12:13:39 UTC, DELETE 12:36:39 UTC. Preserve permanent Iowa subnet. [Evidence](platforms/contactworld/q1_execution.md).

### 2026-12-15 · Q1 · Research operator · b483970

Replacement A/AA and B/BB exact recovery passed, release consumed. Monitor C, D, guard, final in private/q1r2. No further launch. DELETE 12:36:39 UTC. [Evidence](platforms/contactworld/q1_execution.md).

### 2026-12-15 · Q1 · Research operator · b483970

Completed [Q1 results](platforms/contactworld/q1_result.md) on 2381a13. Exact replay passed, 0/24 consequential pairs, headroom 0.01284. Stop for insufficient headroom. Cleanup verified, $0.87 cumulative estimate. No execution remaining. Await independent review. [Evidence](platforms/contactworld/q1_execution.md).

### 2026-12-15 · Q1 · Research operator · cfe0d03

Richard accepted cfe0d03. Q1 closed negative for insufficient headroom. No Q2, repeat or change of menu or thresholds. Preserve ContactWorld. Focused direction assessment only. [Evidence](platforms/contactworld/q1_execution.md).

### 2026-12-15 · Research collaborator · post-Q1 direction assessment

Following acceptance of cfe0d03ff994b0602f30a1db7404b3b87ff31c66 and closure 3e4962a, [ranked problems](assessments/post_q1_direction.md) against [refreshed components](component_registry.md#post-q1--15-december-2026). AP-SysID exposes a translation/yaw trade-off. C3+ demonstrates successive pose goals with shared physics assumptions. AnyGoal measures shorter pose attainment than the full collector, and explicit context with tactile feedback already resolves some handling cases. Recommend hidden-load placement as a scientific priority for owner consideration only. No demonstrated need for a new representation. No new direction selected or execution authorized.

### 2026-12-15 · Research collaborator · one AnyGoal proposal

Richard accepted the scientific priority at 8dde5dd3a30cf5be59fc4b341e07b4b30fe7db0c. [Source audit and proposal](assessments/anygoal_experience.md) distinguish goal shifts from reuse under unknown dynamics. The CoG setting supports a constrained effective-response question. Stock observations, resets and data alone cannot demonstrate retained experience. Six additional references and a related hidden-physics PushT comparison strengthen the conventional and short-history objections. Recommend only a conditional utility study for review. No execution or P3 authorization. Preserve all prior closures.

### 2026-12-15 · Research collaborator · reduced development proposal

Richard accepted the question at db10fb4dfdec1e6db29fd9a83bcbb018f58c41b0. [Development only](assessments/anygoal_development_scope.md) defers the 540-job panel. Known-sign opportunity and rapid fresh identification take precedence over a retention claim. Both collector policies read true CoG, so reuse only isolated geometry. No scientific activity authorized. Added [four comparators](component_registry.md#experience-across-jobs--15-december-2026) and clarified autonomous capacity recovery with a reproducible attempt record for future authorized workloads. No change to scientific, security or financial permissions.

### 2026-12-15 · Research operator · development freeze

Richard approved 4c15eca. Range extraction complete, fixtures passed. Freeze the six development pairs and four conditions before outcomes. Run once within 60 jobs, 3000 physical commands, two local days and zero spend. No training or evaluation split access.

### 2026-12-15 · Research operator · AnyGoal development complete

After approval of 4c15eca, executed frozen 2b01671 once. [Report and offline audit](experiments/anygoal_dev/README.md). All 60 jobs complete, 1,214 commands, $0. Known failed both utility contrasts. First-contact sustained identification 4/12 failed the rapid veto. Close the simplified hypothesis on utility grounds. Preserve large opposing effects and wrong confidence. No general rejection of experience reuse. No held-out execution or learned follow-up.

### 2026-12-15 · Research operator · accepted AnyGoal close-out and contact handling

Independent review accepted 91f7c33d35b6a93d721f6e9b5eb94e971e5c6cf9. Richard closed the simplified hypothesis on utility grounds, with pair 5 preserved, rapid veto unmet and known-controller limitations explicit. Seal 24 evaluation pairs. No optimization, added parameters or repeats. [Focused assessment](assessments/contact_handling.md) recommends Taco conditionally for system reuse. Separate measured handling, placement and actual damage from scientific claims. No architecture decision, execution, acquisition, expenditure or merge.

### 2026-12-15 · Research operator · conditional Taco deployment proposal

Richard accepted the foundation at 0bf8ad4155b512c87d7e2020792dbfcd3447c848. [Protocol](platforms/taco/deployment.md) uses native simulator resets without demonstration trajectories, original calibration, one firm and one gentle request. Proposed $6 including recovery and tax, pending approval. Dual L4 quota, private asset terms and live compatibility unresolved. Four direct competitors added. No generic novelty, deployment, P3 or merge. Preserve all closed findings.

### 2026-12-15 · Research operator · Taco preparation and permission hold

Richard approved 3aaf9e3c2a17f81035ab73281b5db4fac15940a5 including compatible hardware alternatives. [Local preparation](platforms/taco/preparation.md) verified the one-GPU quota, identified a single full G4 Spot route and preserved the private metadata and seven local checks. Await separate Isaac Sim terms acceptance. No allocation, execution or paid submission. Both rollouts remain unattempted. Retain all original limits.

### 2026-12-15 · Research operator · Taco resumption

Richard accepted NVIDIA terms for this private use and approved ad44fc7. Preserve $6 cumulative, 90 billed minutes, one G4 session and 600 commands. Acquisition started and CPU packaging prepared. Neither case attempted.

### 2026-12-15 · Research operator · Private runtime staging

From 9395530, started CPU build 870fa4bf-ed43-42b3-8a16-3ca67915ed01. Preserve partial downloads, switch to sequential verified packing after LaCie contention. Ten local tests passed including mock recovery gates. No VM request or command. Charge build time even if unsuccessful.

### 2026-12-16 · Research operator · Taco packaging recovery

After fc010e9, corrected Kit acceptance on observed import failure. Rejected archive due to independent SHA mismatch. See preparation for both builds and replacement transfer. No allocation.

### 2026-12-16 · Research operator · Policy import

From 50f17e9, private input stream verified. Build two passed simulator imports and failed on pytest. Include pinned upstream dev group. Check build three before proceeding. No VM.

### 2026-12-16 · Research operator · G4 live

From 408df45. Third build passed, private G4 lifecycle verified. Single session consumed. Recover and delete.

### 2026-12-16 · Research operator · Taco stopped

After ed7facc, checker failed despite process success and operator interruption prevented independent release. No policy execution. Provider preemption after 83 minutes. Verified recovery and cleanup. See [terminal report](platforms/taco/preparation.md). Allocation exhausted.

### 2026-12-16 · Research operator · Taco replacement preparation

From 37848fb, enforce checker verdict, add zero-command checkpoint and sensor qualification and detached operator supervision. Eighteen tests passed locally. No new spend or allocation.

### 2026-12-16 · Research operator · Replacement authorized

From 0dc177a, restored exact input, corrected policy log path and submitted one identical source rebuild. Detached authentication passed. No GPU request.

### 2026-12-16 · Research operator · Replacement allocation

From 02a9523, rebuild and admission passed. One G4 in Iowa b after capacity rejection in c. Detached supervision active. Provider DELETE 12:31:22 UTC.

### 2026-12-16 · Research operator · Replacement stopped

After 5036909, compatibility and checkpoint array restore passed. Policy initialization failed on read-only cache. No release or rollout. Operator deleted promptly. Both allocations consumed. Verified archive and cleanup. Local writable copy correction tested without GPU.

### 2026-12-16 · Research operator · Budgeted Taco engineering campaign

From b13d331, owner authorized sequential engineering recovery and €25 gross from credits. Verified account link and restorable input. Credit coverage unresolved at SKU level. Cache validation passed 19 local tests. Updated portable workflow and active-retention rules. No new cloud spend.

### 2026-12-16 · Research operator · Funded Taco campaign started

From ec0e532, Richard clarified gross authorization independent of credits. Verified restored inputs and staged mounted cache correction. One rebuild and detached admission pending. No duplicate execution.

### 2026-12-16 · Research operator · Funded rebuild timeout

After 5ba4d92, build passed construction and timed out publishing digest. No image and no GPU. Preserved verified inputs and build evidence. One-build instruction consumed. Advise targeted larger CPU worker and deadline if separately authorized.

### 2026-12-16 · Research operator · Execution modes

After 2b640cf, continue Taco on existing stack with the previously scoped publication recovery. Separate development from frozen execution. Batch first candidate, Workflows after parity, SkyPilot comparator. No migration or IAM change.

### 2026-12-16 · Research operator · Funded Taco live

After 3d643e8, sequential capacity retries led to one private G4 in Iowa b. Verified provider DELETE at 15:21:26 UTC. Existing detached operator owns release and teardown. No additional services enabled.

### 2026-12-16 · Research operator · Policy startup recovery

Attempt 03 verified checkpoint and normalization loading, then failed hostname resolution. No scientific commands. Recovered and verified cleanup. Attempt 04 uses localhost under the existing network-isolated container. Retain the successful build.

### 2026-12-16 · Research operator · Taco demonstration passed

After 0f438f4, attempt 04 passed independent live preflight and both native tasks succeeded. Verified 285 commands and final placement streaks. Recovered both videos and force traces, removed compute and retained reusable artifacts through 30 December. Preserve all failed engineering evidence. No rerun or scientific intervention.

### 2026-12-16 · Research operator · Model-independent handoff

From 8e74ab4, verified clean synchronized PR #18 and stacked #17/#16, no live VM, and exact TaCo artifacts and video hashes. Consolidated active records and preserved prior authorization history. ContactWorld shared immutability exception remains pending by 18 December 06:00 UTC. TaCo retention ends 30 December 11:51 UTC at latest. No cloud mutation, new science or merge.

### 2026-12-16 · Research operator · GCP workflow checkpoint

From 65faf7b, added development host plans, immutable artifact resolution, synthetic private Batch job and disabled MCP examples. Four local tests and Batch v1 schema validation passed. Live TaCo digest and input generation verified without download. No live infrastructure mutation. OS Login remains blocked for the consumer account. See quick start for minimal qualification authorization.

### 2026-12-16 · Research operator · Batch qualification blocked at IAM

From 6b7cc51, enabled the authorized Batch API. Verified private subnet, worker identity and bounded budget. Worker lacks Batch Agent Reporter. No job, fixture upload, VM or disk. Prepared native cancellation fixture and exact minimum grant request. No IAM mutation or G4 qualification.

### 2026-12-16 · MLOps-01 · Batch CPU qualification recovered and closed

Recovered Codex's `SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt` fix from `452800f`, extended regression coverage to both fixture variants, and reconciled all three CPU attempts from Cloud Audit/Agent/Task logs, Compute Engine operations and GCS objects: `psl-batch-probe-1216a` (failed exit 1 on `CERTIFICATE_VERIFY_FAILED` before TLS fix), `psl-batch-probe-1216c` (succeeded; exact-generation `result.json` and `receipt.json` independently verified and SHA-256 recomputed), and `psl-batch-probe-1216b` (active-task `started.json` uploaded ~41 s before `CANCELLATION_IN_PROGRESS`; job `CANCELLED` in ~287 s admission-to-terminal, ~165 s cancellation-to-terminal). Confirmed `roles/batch.agentReporter` on `psl-worker` and `roles/batch.serviceAgent` on the Google-managed Batch service agent. Exported `1216b` job/task status outside git, deleted `1216b`, and verified empty Batch, VM, disk, MIG, template and pending operation inventories (339 B of synthetic GCS objects remain pending cleanup approval). Estimated cumulative gross cost ~US$0.012–US$0.015 (<US$0.020) against the US$0.10 cap; billed cost unverified. Stopped at CPU closeout; no G4, Workflows, IAM or scientific execution.

### 2026-12-16 · Research archival policy · Google Drive primary long-term archive

Updated archival policy to designate Google Drive (Google AI Pro, 5 TB Google One) as the primary long-term research archive in [archival policy](platforms/gcp/ARCHIVAL_POLICY.md), replacing LaCie as the mandatory destination while retaining GCS for active workload inputs/outputs/recovery and Artifact Registry for reusable runnable images. Evaluated Google Drive for desktop (installed locally, linked to another account; lacks native SHA-256 checks and uses bidirectional sync/internal File Provider cache), `rclone` (not installed; recommended for resumable Drive API v3 uploads, server-side SHA-256 verification, `--immutable` one-way copy and `drive.file` least-privilege scope with a dedicated operator OAuth Desktop client ID), and custom Drive API v3 scripts (fallback only). Observed local archive footprint ~45.3 GB on LaCie plus 1.2 GB in `~/oc01_stage1_artifacts` (~46.5 GB total, <1% of 5 TB and within the 750 GB/24 h Drive upload limit; US$0.00 GCP egress when uploaded from local/LaCie). Personal Drive credentials stay strictly off experiment workers and Git; existing LaCie archives stay untouched until migration and independent restore verification complete. No bulk migration, API activation, tool install, paid transfer or source deletion authorized.

### 2026-12-16 · MLOps-01 cleanup & Drive archival prerequisites

With owner authorization, deleted all five synthetic Batch CPU probe objects (339 B total) by exact `--if-generation-match` from `gs://predictive-state-learning-p1-artifacts/` after local archival and SHA-256 verification, and confirmed live `inputs/psl-batch-probe-*` and `runs/psl-batch-probe-*` listings are empty. Installed `rclone v1.76.1` locally via Homebrew and enabled `drive.googleapis.com` in `predictive-state-learning` (`operations/acat.p2-978415941548-91a73b1c-679e-4de1-bf45-652ee9667838`). Stopped before Console OAuth Desktop client creation, `rclone` configuration, bulk migration or source deletion.

### 2026-12-16 · Reusable GCP workflow tooling & live read-only readiness

Added reusable, zero-mutation GCP workflow modules under `research/platforms/gcp/`: `archive.py` (Drive manifest freeze, one-way `--immutable --checksum` upload/verify and restore SHA-256 check), `ledger.py` (append-only JSONL attempt ledger with credential/token rejection), `plan.py template` (native GCE instance template command renderer), `batch_g4.py` (render-only non-stepping G4 Batch preflight spec), `workflows_batch_supervisor.yaml` (draft/un-deployed Cloud Workflows supervisor reserving 240 s Batch teardown), and `check_readiness.py` (read-only GCP + Drive readiness inspector). Live `check_readiness.py --strict` passed (`0` active instances/disks/MIGs/templates/Batch jobs/pending ops, `privateIpGoogleAccess=True`, `psl-worker` enabled, expected APIs active, held `workflows`/`developerknowledge` APIs disabled, live TaCo artifact valid, `psl-gdrive:` isolated to `predictive-state-learning`). Focused GCP/SmolWAM regression tests passed (19 passed, 8 subtests). No GPU allocation, live Batch submission or Workflows deployment.

### 2026-12-16 · MLOps consolidation (Work Packages B–F & archival review reconciliation)

Reconciled all five points of the PR #18 archival policy review (`PRR_kwDOWNTcZc8AAAABfEDp4w`) in `ARCHIVAL_POLICY.md` and `archive.py`: added `--drive-skip-gdocs`, explicit `rclone checksum sha256`, and `rclone lsjson -R --hash --hash-type sha256` Drive file-ID/duplicate/missing-hash inventory auditing; passed live synthetic interruption, `--immutable` collision, SHA-256 audit, and restore qualification (`_qual_interrupt`, 3 files, purged cleanly); and passed explicit `checksum` + `audit` on all four local Drive bundles (173 files). Extended `batch_g4.py` (`taco-g4` and `smolwam-l4`), added `plan.py cost`, updated `workflows_batch_supervisor.yaml` (`max_queue_seconds`, optional GCS receipt metadata check), re-verified OS Login profile read-only (`104500187873672029196`, zero POSIX accounts/SSH keys), and consolidated `BATCH_GPU_QUALIFICATION.md`, `WORKFLOWS_QUALIFICATION.md`, and `QUICKSTART.md`. Focused regression tests passed (20 passed, 8 subtests). LaCie → Google Drive upload (`task-349`) remains running; zero GPU allocation, live Batch submission, Workflows deployment or source deletion.

### 2026-12-16 · Google Drive research archive migration verified and closed

Completed `psl-gdrive:predictive-state-learning/` archival across LaCie (`13,108` files, `45,665,610,854` B), local bundles/evidence (`173` files, `1,319,982,247` B), and frozen manifests/Drive inventories (`21` files, `8,141,985` B): **13,302 files / 46,993,735,086 B (43.766 GiB)** total, `49.364 GiB` used of `5 TiB` (`4.952 TiB` free), **US$0.00 GCP egress**. Explicit `rclone checksum sha256` and `archive.py audit` passed with `0` differences, `0` missing/extra paths, `0` duplicate Drive IDs, and `verified_sha256: true` across every bundle. Independent `archive.py restore-check` matched exact SHA-256 on all 5 authoritative files (`taco-vitasoy-01` firm video `defcd0c6...`, gentle video `bd852e89...`, `force-and-motion.png` `98766f9d...`, MLOps-01 `1216c-result.json` `5bc7497c...`, and OC01 `examples_Aonly_s0.npz` `d168c1ac...`). All LaCie, local, GCS and Artifact Registry sources remain untouched; LaCie is safe to eject.

### 2026-12-17 · Final infrastructure qualification: review fixes, live Workflows deployment & gated G4 hold

Applied independent review fixes across `research/platforms/gcp/`: pinned exact `bundle04.tar.gz#1797429822679277` (17,512 B, SHA-256 `1afc45eb...`) in `artifacts.json`/`plan.py`; rewrote `batch_g4.py` (`taco-g4`) as a 3-runnable COS pipeline matching `worker.py`/`guest.sh` (staging + SHA-256 verification of `bundle04` and `inputs.tar`, isolated `--runtime=nvidia --network=none` `/code/guest.sh preflight`, and `alwaysRun` `preflight.tar.gz` + `receipt.json` upload); fixed `workflows_batch_supervisor.yaml` `switch` syntax, `try.steps` nesting, `maxRetryCount` fail-closed check, `delete_warning` reporting, `delete_on_terminal` guard, and replaced missing `googleapis.batch.v1.projects.locations.jobs.cancel` connector method with authenticated `http.post` `:cancel` (`OAuth2`). Activated authorized `workflows.googleapis.com` (`operations/acat.p2-978415941548-378dab50-f569-47dd-a2af-cecdf3b49c64`), deployed temporary `psl-batch-supervisor-qual` (`us-central1`, revision `000001-b97`, `psl-worker`), verified live fail-closed `maxRetryCount` rejection (`19ed8c18-...`) and live `403 PERMISSION_DENIED` IAM boundary on `batch.jobs.create` (`397c6c02-...`, `0` Batch jobs created), deleted the temporary workflow (`operation-1797466214368-662c937340515-b232b753-ea58d088`), and confirmed `check_readiness.py --strict` passed (`0` active instances, disks, MIGs, templates, Batch jobs, pending ops, and Workflows). Preserved the US$2.00 authorization ceiling unspent (`$0.00` spent): because live Workflows → Batch supervision is blocked by missing Workflow SA IAM (no IAM grants authorized), held `taco-g4` Batch preflight cleanly behind the supervision gate without bypass.

### 2026-12-17 · Final IAM resolution, Cloud Workflows live qualification & G4 stockout closeout

Created key-free `psl-workflows@predictive-state-learning.iam.gserviceaccount.com` (`117363543473169092582`) with project `roles/batch.jobsEditor` and `roles/logging.logWriter`, `psl-worker`-only `roles/iam.serviceAccountUser`, and conditional `runs/*/receipt.json` `roles/storage.objectViewer` (`IAM.md`, before/after policies archived under `/tmp/psl-iam-evidence/`). Hardened `workflows_batch_supervisor.yaml` with `validate_workload_policy` guards, `psl-config-sha256-{0,1}` 32+32 hex config-hash verification across `409` duplicates (respecting GCP's 63-char label value limit), non-blocking `http.post` job submission (bypassing `batch.v1.jobs.create` connector blocking), `text.url_encode(receipt_object)` for GCS metadata reads, and `teardown_confirmed`; updated `batch_g4.py` for native `batch-cos` GPU execution (`installGpuDrivers: true`, tarball unlinking, `900 s` default). Live `psl-batch-supervisor-qual` (`000005-e62`) passed all supervision tests: policy rejections (`77ca4767-...`, `36ab62da-...`), async disconnect recovery + independent SHA-256 verify (`wfok01` / `1087649d-...`, `5bc7497c...`), duplicate mismatch fail-closed (`b86aa9f3-...`), duplicate match (`e7bf63c3-...`), negative `403` `result.json` conditional-IAM boundary (`0f753b56-...`), supervisor-interruption operator takeover (`wfcancel01` / `5c3ba5e2-...`, `128.20 s` Batch teardown), and non-blocking `execution_deadline_exceeded` (`wfcancel02` / `5e394546-...`, `166.20 s` teardown). Following Workflows pass, submitted one bounded `taco-g4` preflight (`psl-batch-g4-qual-01`, `5bbd6abc-...`), which hit `ZONE_RESOURCE_POOL_EXHAUSTED` (`g4-standard-48` Spot stockout in `us-central1-{b,c,f}`) and auto-cancelled cleanly at `300 s` `queue_deadline_exceeded` (`37.27 s` queue teardown, `runDuration: 0s`, `$0.00` GPU/VM spend). Stopped GPU attempts cleanly per policy, deleted `psl-batch-supervisor-qual` and probe Batch/GCS objects, verified `check_readiness.py --strict` empty inventory, archived all qualification evidence (`41` files, `172,985` B) to Google Drive with checksum/audit/restore-check, and recorded retention-extension recommendations for ContactWorld (18 Dec) and TaCo (30 Dec).

### 2026-12-17 · Infrastructure freeze and research transition

Closed the dedicated MLOps development phase with zero additional cloud workloads, rebuilds, transfers or IAM changes. Preserved all qualified infrastructure (`psl-workflows` IAM, private VPC/subnet, Artifact Registry images, staged GCS inputs, and verified Google Drive / LaCie archives), explicitly classified Batch G4 runtime compatibility as unverified due to capacity stockout (`ZONE_RESOURCE_POOL_EXHAUSTED`) rather than software failure (no standalone repeat), preserved headless Compute Engine (`cos-125-19216-903-17`) as the qualified GPU fallback, deferred interactive OS Login and further infrastructure integrations, and kept ContactWorld/TaCo retention extensions pending explicit owner approval. Recorded standing execution rule for future scientific assignments: perform required non-stepping qualification immediately before authorized GPU execution, reuse existing pinned artifacts, and autonomously resolve routine capacity and engineering issues within the approved budget. Prepared stacked draft PRs #16, #17 and #18 for independent review without merging.

### 2026-12-17 · NIG-CWM Stage 0 authorization, local/CPU qualification & Stage 1 pause gate

Reconciled PR #18 (`research/contactworld-system-readiness`) head discrepancy between the MLOps handoff (`78998e7e`) and Research Master Handoff (`c5303a66`, two doc-only commits `ef1e2adb` and `c5303a66`). With explicit owner authorization for Stage 0 only (`2026-12-17`), branched `research/nig-cwm-kill-test` from `c5303a668ebfaef40fc0a40a4a125d265c48c50a` and implemented the standalone `nig_cwm/` PyTorch package (`LatentPreWhitener`, `GatedResidualPredictor`, `O(r^3)` discounted `NIGCWM`, `L_NIG-EB`, Two-Factor certificate `(z_cf, F1, F2)`, and parameter-matched `ALPaCABaseline` / `NominalPredictor`). All 9 Stage 0 automated tests (`tests/test_nig_cwm.py`: Woodbury `< 1e-5` at `d=64, r=8` for `beta in {1.0, 0.95}`, zero-knob `0.0` identity, whitener stats, `vmap(jacfwd)` gradient flow, certificate monotonicity, witness gate) and all 61 existing E01 tests passed (`$0.00` cloud spend, zero downloads). On the 3-seed 2D synthetic stick-slip + hidden wall witness (`NIG-CWM` `10,308` params vs `ALPaCA` `10,464` params), `NIG-CWM` achieved whitened counterfactual MSE `0.002585` vs `ALPaCA` `0.010973` (`-76.4%`, 95% paired bootstrap CI `[0.007420, 0.009566]`) and `Nominal` `0.011263` (`-77.1%`), Factor 2 OOD AUROC `1.000` (vs `ALPaCA` `0.500`), and bounded `max ||J_k||_F = 5.48` with zero NaNs. Refreshed `component_registry.md` (confirming `SadmanPinon/lememoire` @ `120bf9c4` remains unpublished project-page only and `galilai-group/counterfactual-WM` @ `5c84bba9` MIT release), estimated `smolwam-l4` 24 GPU-h Stage 1 gross cost at `$23.51` via `plan.py cost`, and stopped at the hard pause gate awaiting explicit owner authorization for Stage 1.

### 2026-12-17 · NIG-CWM Stage 1 execution & Gate 0 stop (`GATE0_STOP`)

Under explicit owner Stage 1 authorization (`<= 24 GPU-h`, `<= $30 USD`), built pinned image `nig-cwm@sha256:005e3cef...`, staged SHA-256-verified `LeWM` PushT assets (`weights.pt#1797528680935186`, `pusht_expert_train.h5.zst#1797529382135311`, `anygoal_manifest.json#1797528677591146`), and executed frozen preflight + Gate 0 on headless Compute Engine L4 across runs `01–06` (`~3.74 GPU-h` cumulative, `~$2.86` est. compute+disk gross via `plan.py cost` plus cross-region pulls, pending Cloud Billing reconciliation). After resolving ZCA regularization (`relative_eps=0.05`, `eff_eps=0.04073`) and PushT nominal friction (`block_friction=0.0`, `with_target=True`), `psl-nig-cwm-stage1-06` (`us-east4-c`, `nig_cwm_code_v4.tar.gz#1797540989719308`) verified full nominal parity (`100%` H5 GT replay, `0.0293` 1-step whitened MSE, `100%` official `receding_horizon=5` closed-loop CEM), then stopped cleanly at Gate 0 (`GATE0_STOP`): warm-started `receding_horizon=2` (`20` blocks) collapsed closed-loop CEM (`nominal 0.0`, `cwm 0.0`, `oracle 0.01`), and `OracleJEPAAdapter` (`~377k` params, `c_true`) failed to beat unadapted `Nominal` on held-out paired counterfactuals across Regimes 1 & 2 (`oracle_cf_mse = 3.542` vs `nominal_cf_mse = 2.237`, `-58.3%`; `cwm = 5.425`). Gates 1–3 (`NIG-CWM`, `ALPaCA-JEPA`, `LeMémoire`) did not run per the frozen stopping rule. Deleted VM `psl-nig-cwm-stage1-06` and temporary subnet `psl-tmp-east4` immediately; `check_readiness.py --strict` confirmed zero leaked resources. Recorded results and plots in `research/experiments/NIG_CWM/` ([stage1_report.md](experiments/NIG_CWM/stage1_report.md)).

### 2026-12-18 · NIG-CWM Stage 1 Gate 0 Harness Repair & closure (`GATE0_CONFIRMED_NO_HEADROOM`)

Executed the owner-approved bounded Gate 0 Harness Repair (`psl-nig-cwm-stage1-07` in `us-central1-b`, `nig_cwm_code_v5.tar.gz#1797552160538799`, `43 min` = `0.72 GPU-h`, `$0.70` computed gross via `plan.py cost smolwam-l4 43`; cumulative Stage 1 runs `01–07` `~4.46 GPU-h` / `~$3.56` est. compute+disk gross) keeping all locked thresholds and the Kill Rule unchanged. Fixed closed-loop CEM across all arms to verified official `receding_horizon=5` (`100%` H5 nominal parity), anchored `OracleJEPAAdapter` (`~386k` params) directly onto frozen `P_0` with zero-init conditioning and 3-frame history (`HISTORY_FEAT_DIM = 596`, `oracle_zero_init_max_diff = 0.0`, held-out multi-world `val` rollout MSE `0.5397 -> 0.3951` at best epoch `40`), and evaluated `n=100` paired Regimes 1+2 counterfactuals across **raw (primary)**, **diagonal-standardized**, and **ZCA** spaces. Even with all harness repairs verified, `Oracle` failed Gate 0 in every space (`raw`: `0.1997` vs `Nominal 0.1916`, `-4.23%`, 95% CI `[-0.0186, +0.0023]`, vs `CWM 0.4460`; `diag_std`: `0.2826` vs `0.2694`, `-4.91%`; `zca`: `2.4536` vs `2.2370`, `-9.68%`), and closed-loop `RH=5` (`15` blocks) achieved `0.01` (`Oracle`), `0.02` (`Nominal`), and `0.01` (`CWM`). Halted cleanly with `GATE0_CONFIRMED_NO_HEADROOM` before Gates 1–3; deleted `psl-nig-cwm-stage1-07`, passed `check_readiness.py --strict` (`0` active resources), and closed frozen-LeWM PushT Stage 1 ([stage1_report.md](experiments/NIG_CWM/stage1_report.md)).

### 2026-12-18 · Owner decision · ContactWorld Artifact Registry retention extended

Verified live read-only at ~09:45 UTC on 18 December 2026 (following the 06:00 UTC governance deadline) that `us-central1-docker.pkg.dev/predictive-state-learning/psl-smolwam/contactworld:cwpeg03` (`sha256:d2aecccf645a9dcb222c471b9010a5ea9f71f7721aff34e87964d1b529f1419b`, `7,542,934,060` B) remains intact with repository `immutableTags: true` and no `cleanupPolicies`, alongside intact sibling images (`smolwam:2828605`, `taco@sha256:34cc7001...`, `nig-cwm@sha256:005e3cef...`), and confirmed zero live ContactWorld objects remain in `gs://predictive-state-learning-p1-artifacts/`. With explicit owner approval (`2026-12-18`), recorded a bounded 14-day retention extension for `contactworld:cwpeg03` through **1 January 2027 06:00 UTC** (~US$0.44 gross at the existing $0.95/month upper estimate). Zero cloud mutations, no `immutableTags` toggle, no image export or deletion.

### 2026-12-18 · NIG-CWM Stage 1 Final Reachable-Goal Gate 0 Check & Permanent PushT Closure (`run-08`)

Executed the owner-approved final Gate-0-only check on `smolwam-l4` (`psl-nig-cwm-stage1-08` in `us-central1-b`, `nig_cwm_code_v6.tar.gz#1797586955876384`, `37 min` = `0.62 GPU-h`, `$0.60` computed gross via `plan.py cost smolwam-l4 37`; cumulative Stage 1 runs `01–08` `~5.08 GPU-h` / `~$4.16` est. compute+disk gross) after fixing reachable H5-derived start–goal pairs (`h5_goal_pool_size = 250`), action exploration/CF ranges (`[-0.50, 0.50]`), joint stick-slip + wall training physics (`kind == 3`), and Appendix A alignment (`_TrainablePredictorBackbone` for `P` with frozen `E` + 1-step + 5-step loss). Preflight passed the `>= 70%` hard nominal CEM gate at **`100.0%` (`20/20`)**, and `Oracle` (`max_diff = 0.0` at init) improved held-out multi-world `val` MSE (`1-step: 0.09075 -> 0.06489`, `-28.5%`; `5-step: 0.27381 -> 0.15420`, `-43.7%`). Across `n = 100` paired `R1+R2` episodes, `Oracle` beat both `Nominal` and `CWM` in every space and gave strong R1 gains (`+34.27%` CF reduction, `0% -> 30%` CL), yet R2 stick-slip+wall gains remained limited (`+14.07%` CF reduction, `28%` vs `38%` CL), leaving combined metrics below the locked Gate 0 bar (`+27.27% < +30%` raw CF reduction, 95% CI `[+0.01261, +0.02476]`; `+10.0 pp / +14.0 pp < +15 pp` CL at `29%` vs `19% / 15%`). Per the locked Finality Rule, permanently closed frozen-`LeWM` PushT (`GATE0_CONFIRMED_NO_HEADROOM`) without executing Gates 1–3; deleted `psl-nig-cwm-stage1-08` and verified `check_readiness.py --strict` clean ([stage1_report.md](experiments/NIG_CWM/stage1_report.md)).

### 2026-12-18 · NIG-CWM Step A (`simglucose` FDA UVA/Padova T1D) local CPU execution (`GATE0_NO_HEADROOM_SIMGLUCOSE`)

Following review of `0c3ebbb`, implemented standalone Step A under `nig_cwm/simglucose/` (`simglucose==0.2.11`, disjoint `18` train / `12` test patients, `20-min` control steps = 20×1-min ODE substeps, frozen 1D-CNN `SIGReg-JEPA` `z_dim=32` in raw SIGReg space without ZCA whitening, matched-capacity comparators, and batched `H=8` glycemic CEM/MPC with an observable-IOB non-stacking cap and PLGS `< 80 mg/dL` guard) strictly on Mac M1 CPU (`$0.00` cloud spend, `peak_rss = 0.257 GB <= 5.5 GB`, `elapsed = 22m 59.5s <= 90 min`). After repairing early preflight confounding (`P_0` trained on deconfounded exploratory boluses + nominal-adult calibration yielding `p0_meal_60g_delta_bg_h6 = -29.49 mg/dL`), Preflight passed all locked thresholds (`probe_val_r2 = 0.9937`, `RMSE = 5.84 mg/dL`, `nominal_cl_tir_pct = 93.59% >= 70%`, `nominal_cl_hypo_pct = 2.90% <= 5%`). At **Gate 0 (`n = 100` paired `R1+R2` shifted episodes)**, `Oracle` (`oracle_zero_init_max_diff = 0.0`, `best_epoch = 24`) improved held-out chunk rollouts (`1-step: 0.0605 -> 0.0402`, `-33.6%`; `5-step: 0.1793 -> 0.0751`, `-58.1%`) and cut closed-loop hypoglycemia (`14.84% -> 7.64%`, `-48.48%` vs `Nominal`, `-52.35%` vs `CWM`), yet fell short of all locked Gate 0 headroom thresholds (`+6.48 pp < +15.0 pp` TIR vs `Nominal 69.14%`; `-48.48% < -50.0%` hypo; `-39.41% < -50.0%` LBGI; `+1.03% < +30.0%` raw CF MSE at `0.5005` vs `0.5058`, 95% CI `[-0.0490, +0.0602]`; `28/100` CF branch contexts started `< 70 mg/dL` under fixed adult `0.022 U/min` prefix basal). Stopped cleanly at `GATE0_NO_HEADROOM_SIMGLUCOSE` before Gates 1–3 with zero post-hoc threshold or hyperparameter changes ([report.md](experiments/NIG_CWM_SIMGLUCOSE/report.md)).

### 2026-12-18 · NIG-CWM Step B (`counterfactual-WM @ 5c84bba`, `HandReach` & `Ball-in-Cup`, `DINOv2-S`) execution & Gate 0 stop (`GATE0_NO_HEADROOM_CWM_BENCH`)

Implemented `nig_cwm/cwm_bench/` (raw `384`-d `DINOv2-S` CLS features, zero ZCA whitening, parameter-matched `BlindFactualPredictor`, `PhysicalReadoutHead`, exact `CWMTransportAdapter`, `NIGCWMCWMAdapter`, `ALPaCACWMAdapter`, `LeMemoireCWMAdapter`, and privileged `OracleCWMAdapter` with `zero_init_max_diff = 0.0`) and built pinned MIT runtime `us-central1-docker.pkg.dev/predictive-state-learning/psl-smolwam/nig-cwm-cwmbench@sha256:c67c854f6b7928619558e5316c2d2c018f1fde1fde75730ac4d9fb43e0f59bba` via Cloud Build (`49412852-d33c-4201-a55c-7ac2dfd10fcb`, `13m 17s` after two failed initial builds `2bd76b8c` and `cf3e7bc2`). Due to `ZONE_RESOURCE_POOL_EXHAUSTED` across 12 US/EU/NA regions, executed on `g2-standard-4` (`1x L4`, `STANDARD`) in `northamerica-northeast2-a` (`stepb-01`, `96 min` = `$1.5568` VM+disk gross, exited `125` on COS CDI `--gpus all` / GCS `storage.objects.list` / missing `poweroff`) and `asia-east1-a` (`stepb-02`, `22 min` = `$0.3568` gross, fixed CDI/REST upload and caught warm-up disturbance leak into parent anchor `z_0`, fixed in `nig_cwm_stepb_v2.tar.gz#1797608178489471` + `_save_step_b_plots` guard; `stepb-03`, `17 min` = `$0.2757` gross, `elapsed = 922 s`, `run_step_b = 590.3 s`). On `psl-nig-cwm-stepb-03` (`exit_code = 0`, `MUJOCO_GL=egl`, offline `DINOv2-S @ 4610ca14...`), `pytest -m sim tests/test_sims.py -k "hand or cup"` passed (`5 passed, 5 deselected`, `sim_pytest_exact_sha256 = true`), and `HandReach` Preflight parity cleared every locked bar (`readout_held_r2 = 0.9866 >= 0.90`, `lam = 0.0` `CWM 91.44%` vs `Blind 19.22%`, `lam = 1.0` `CWM -2.73%` vs `Blind 37.41%`). At Gate 0 (`Regime 2 = r2a_lam1 + r2b_sat`), `OracleCWMAdapter` (`900` unlabeled persistent episodes, `epochs_adapt = 24`) achieved `48.88%` on `r2a_lam1` and `20.25%` on `r2b_sat` -> combined mean `34.56%` vs `Blind 20.91%` (`+13.65 pp < +25.0 pp`) and `CWM -44.88%`, stopping cleanly at `GATE0_NO_HEADROOM_CWM_BENCH` without executing `Ball-in-Cup` or Gates 1–3 (`2.25 GPU-h` / `$2.1893` computed VM+disk gross, plus cross-region pulls and `~20.8 min` Cloud Build, pending billing reconciliation). Deleted `psl-nig-cwm-stepb-03` and `psl-tmp-asia-east1` (`2026-12-18T15:53:23Z`), verified all 8 GCS output checksums against `receipt.json#1797609148349442` and confirmed `check_readiness.py --strict` passed (`0` active resources, [report.md](experiments/NIG_CWM_CWM_BENCH/report.md)).

### 2026-12-18 · NIG-CWM Step B Final Repaired Gate 0 Check & Retirement (`stepb-04`, `GATE0_NO_HEADROOM_CWM_BENCH`)

Following owner authorization for one final bounded Step B repair within the remaining balance (`<= 7.75 GPU-h` / `<= $7.80 USD` gross), diagnosed and fixed two bugs locally (`$0`) in `nig_cwm/cwm_bench/`: (1) applied CWM's exact `residual_transport` / `readout_transport` anchoring (`apply_residual_transport`, `apply_readout_transport`, plus Attempt 2–3 `_cem_plan_retry` readout anchoring) uniformly across `Oracle`, `ALPaCA`, `LeMémoire`, and `NIG-CWM` (fixing `stepb-03`'s unanchored predictions that left `Oracle` exposed to `DINOv2-S` visual state error), verified to match Additive `CWM` identically when `u_hat = 0` (`max_diff = 0.0` vs anchored `f_nom`, `< 1e-5` vs `CWMTransportAdapter`); (2) upgraded `BlindFactualPredictor` (`f_nom`) to a 2-block width-`1024` pre-LN residual MLP and scaled `StepBConfig` to `n_train_eps = 4000`, `train_ep_len = 6`, `f_nom_steps = 8000`, `readout_steps = 4000`, `epochs_adapt = 30`, plus fixed the `inrange_ep` removed-key bug (`include_none=False` episodes matching `r3_ep`). Executed `psl-nig-cwm-stepb-04` (`g2-standard-4`, `1x L4`, `asia-east1-a` after `us-central1-{a,b,c}` stockout, `nig_cwm_stepb_v3.tar.gz#1797610929756355`, `27 min` = `0.45 GPU-h` = `$0.4378` VM+disk gross; cumulative Step B `stepb-01..04` = `2.70 GPU-h` / `$2.6271` computed `us-central1` list-rate gross). `HandReach` Preflight cleared all thresholds (`sim_pytest` `5 passed in 9.34s`, `readout_held_r2 = 0.9885`, `f_nom_val_mse = 0.4970`, `lam=0` `CWM 95.39%` vs `Blind 20.73%`, `lam=1` `CWM 11.31%` vs `Blind 44.87%`). At Gate 0, anchored `Oracle` rose from `48.88% -> 66.90%` (`+18.02 pp`) on pure multiplicative `r2a_lam1`, yet scored `10.11%` on nonlinear saturation `r2b_sat` -> combined `Regime 2` mean `38.50%` vs `Blind 23.77%` (`+14.74 pp < +25.0 pp` Gate 0 bar) and `CWM -37.12%`. Stopped permanently at `GATE0_NO_HEADROOM_CWM_BENCH` (`exit_code = 0`) without post-hoc tuning and retired `NIG-CWM` on `CWM_BENCH`; tore down `psl-nig-cwm-stepb-04` and `psl-tmp-asia-east1` (`2026-12-18T16:49:50Z`), verified all 8 GCS output checksums against `receipt.json#1797612522329746`, and confirmed `check_readiness.py --strict` passed ([report.md](experiments/NIG_CWM_CWM_BENCH/report.md)).
