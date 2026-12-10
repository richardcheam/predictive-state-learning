# Final Research Proposal and Project Plan

**Predictive State Learning for Continuous Intelligence**

Status: **single authoritative draft of the consolidated research proposal and project plan, amended 2026-12-10 after the final pre-approval review; **approved by the owner and merged with PR #1 (foundation commit `72313a6`, merge commit `027b670`), 2026-12-10.** It consolidates the [charter](charter.md), [decision log](decision_log.md), [literature register](literature_review.md) and [E01 protocol v0.2.3](experiments/E01/protocol.md). The current state and next action are in [NEXT.md](NEXT.md). Detailed experimental specifications stay in the protocol, which governs where the two differ. Approval of this document, given on 2026-12-10, together with the owner's explicit authorisation of CPU-only M1 implementation on branch `research/m1-instrument`, does not authorise neural training, M2, new learning mechanisms, paid compute, manuscript submission or merging the M1 pull request; each needs a separate explicit owner decision (§12). Current status: [NEXT.md](NEXT.md).

## Summary

Agents that act over long periods observe far more than they can store, and the objective that makes an observation important often arrives only later. Predictive representation learning, in which a model learns a compact state by predicting the consequences of actions without task labels, is a leading route to general-purpose states for such agents. This project asks what such states keep when their capacity is limited and the objective is unknown while they are learned: specifically, whether compact predictive states preserve evidence that later decisions need, and if not, why.

The first experiment, E01, builds a small, fully controlled environment in which the information available to an agent, the information later decisions require, and the information competing for the agent's limited state can all be computed exactly. It then tests whether standard predictive objectives lose decision-relevant evidence under capacity pressure from predictable but irrelevant content, and whether known remedies remove the loss. The answer, positive or negative, determines whether later stages (persistent states across episodes, multiple modalities, reasoning over predictive states, continuous interactive systems) can rely on predictive pretraining for memory or need a decision-aware mechanism.

No novel architecture, learning objective or scientific contribution has been established. Closely related questions are actively studied (§3), and the generic observation that predictive models can discard useful information is prior art.

## 1. Motivation and significance

### 1.1 The problem

A learned state is useful for decisions only if it retains what the decisions will need. When the objective is known during learning, theory says what to keep: information states and value-equivalent models preserve exactly what predicts reward or value under the relevant policies (§3.1). Continuous agents rarely have that luxury. A household robot, a camera-based assistant or a mobile agent observes a stream whose later uses are unknown, and must decide what to carry forward before any question arrives.

Predictive learning offers a label-free answer: keep whatever helps predict future observations under possible actions. If prediction were exact and capacity unlimited, this would suffice for any objective defined on future observations (§4.4). In practice states are compact, prediction is approximate, and much predictable content is irrelevant. A prediction loss rewards modelling an easily predicted moving pattern far more than retaining a fact that will not influence the next observations until much later. Whether, when and why this leads to wrong decisions is the subject of this project.

### 1.2 Concrete examples

- **Physical memory.** A robot tidying a kitchen opens a drawer, sees the scissors, closes it and moves on. Ten minutes later it is asked to cut a piece of tape. The scissors are no longer visible and nothing at the time marked them as important. Meanwhile a ceiling fan has been turning in view throughout, easy to predict and irrelevant.
- **Physical properties revealed by interaction.** Pushing a box reveals that the floor is slippery. Later the robot must push a different object on the same floor; the right force depends on evidence that is no longer visible (the setting studied by LATER, §3.2).
- **Continuous interaction.** A camera-based assistant watching a workspace must decide which details to keep before the user asks anything; streaming video models face the same problem with token budgets.
- **E01's controlled version.** In a small grid room the agent explores along a fixed route. It sees that the blue door is locked and that a yellow key lies in an alcove; later, at the same position and view, it is asked either to reach the room behind the blue door or to reach a goal without opening any door. Two agents with identical current views but different histories should choose differently. Decorative tiles change colour in predictable cycles throughout, competing for the agent's limited state.

### 1.3 Significance

- **Scientific.** Existing theory characterises sufficient representations when the objective is known. This project studies the objective-unknown case under a finite budget, where the question becomes which information a label-free objective prioritises and at what cost to later decisions.
- **For the long-term vision.** If predictive pretraining reliably retains decision-relevant evidence, continuous agents can build memory on it; if it does not, the failure mechanism tells us what a decision-aware mechanism must fix.
- **Methodological.** Most embodied benchmarks cannot tell whether a failure arose because evidence was never observed, was observed but discarded, was retained but not used, was outside the training data, or was an artefact of evaluation. E01's exact oracles are designed to separate these.

## 2. Research question and scope

**Question.** Can a compact learned predictive state preserve evidence from experience that is needed to evaluate alternative future interactions under partial observability, when the downstream objective is not known while the representation is learned?

**Initial scope (E01).** Delayed objectives with within-episode memory. The objective is sampled after the exploration history ends and the agent chooses among fixed candidate action sequences. Cross-episode persistence, continual learning and objectives that change during an episode are not tested.

| Claim type | Meaning | In E01 |
|---|---|---|
| T1 | Objective withheld during representation pretraining | Yes |
| T2 | Compositional utilities over known outcome features (non-additive utilities need joint outcome predictions) | Yes |
| T3 | Transfer to new outcome features with limited probe supervision | Yes |
| T4 | Genuine zero-shot objective generalisation to new outcome semantics | No |

## 3. Related work and positioning

Check levels are recorded in the literature register: five papers were read in full; most others at abstract or bibliographic level.

### 3.1 Foundations

- **Predictive and information states.** Predictive state representations use predictions of future observations under action sequences as state (Littman, Sutton and Singh 2001). An information state is a history summary sufficient to predict reward and its own next value; approximate information states bound the loss of planning on them (Subramanian et al. 2022). Ni et al. (2024) show that observation-predictive recurrent states imply self-predictive ones, that self-prediction plus reward prediction yields value sufficiency, and that self-prediction alone is trivially satisfied by a constant representation.
- **Objective-directed compression.** Value-directed compression of POMDPs (Poupart and Boutilier 2002) and the value-equivalence principle (Grimm et al. 2020) preserve only what given policies and value functions require. Both assume the relevant objectives are known.
- **Transfer to new objectives.** Successor features (Barreto et al. 2017) and forward–backward representations (Touati and Ollivier 2021) transfer to new rewards linear in known features or inferred from labelled data. Jeen et al. (2025) extend forward–backward models with memory to partially observed settings.
- **Auxiliary predictions.** General value functions (Horde, 2011) and random action-conditioned predictions (Zheng et al. 2021) are strong label-free auxiliary tasks.
- **Probing.** What a representation contains is relative to the decoder used (usable information, Xu et al. 2020); probes need memorisation controls (Hewitt and Liang 2019). Memory Maze (2022) and Gregor et al. (2019) probe memory and belief states in partially observed 3D environments.

### 3.2 Closest recent work (full text read)

| Work | What it establishes | What it leaves open for this project |
|---|---|---|
| CALI (2026) | Predictable distractors displace control-state information from JEPA latents as their number grows; states can stay linearly decodable yet misrank candidate plans; latent-change inverse dynamics preserves control information. | Fully observed single frames; objective known at planning; predictability not varied independently of quantity; no quantized budget. |
| CLWM (2026, workshop) | "Counterfactual collapse" under partial observability; a contrastive objective using privileged outcome labels improves planning; an outcome-based separability audit tracks success across five baselines. | Uses outcome labels and reward in training, so not objective-withheld; no supervision-matched controls; no capacity or distractor manipulation. |
| LATER (2026) | Delayed physical evidence can be retained by frozen memory banks; matched-history interventions with the query fixed show predictions depend on earlier evidence; later memory updates can overwrite useful evidence. | Modest effects with 2–3 seeds; objective known at planning; no exact account of what was identifiable; budget in FP32 scalars. |
| Jeen et al. (2025) | Reward-free pretraining with memory generalises to unseen tasks under short-range partial observability (noise, flicker, dynamics context). | No delayed evidence, capacity budget or distractor competition; no diagnosis of what information is lost. |
| Ni et al. (2024) | Theory linking predictive objectives to decision sufficiency; observation prediction degrades faster than self-prediction with unpredictable distractors; observation prediction is strongest on deterministic MiniGrid. | Encoders always trained with reward; distractors unpredictable; no capacity budget. |

### 3.3 Other related work

LeWorldModel and PLDM (reward-free JEPA latent dynamics for planning), PAST-WM (persistent action-consequence states from video), D-JEPA (decision-local prediction gaps among candidate futures), LRC-JEPA (competition between dynamics and predictable context in compact latents), Later-Use Memory (choosing what a streaming video model keeps before questions arrive), MEMAUDIT (exact oracle evaluation of budgeted memory writing for language agents), and memory benchmarks (POPGym, Memory Gym, Memory Maze).

### 3.4 Positioning

Established, and not claimed by this project: predictive models can discard useful information; predictable distractors can displace task-relevant state; decodability does not imply decision quality; memory helps objective-agnostic pretraining under partial observability; matched-history interventions and candidate-bank evaluation against simulator outcomes are existing methods.

Not reported by any of the works read in full, and therefore where E01 could add evidence if its hypotheses hold: the combination of objective-withheld predictive pretraining, delayed evidence under partial observability, exact oracles separating unavailable, discarded and unexploited information, a quantized state budget, and distractor predictive information demand (and, where separable, predictability) varied independently of quantity. This is a statement about what was found, not a novelty claim; positioning will be revisited against the literature at each publication-readiness assessment.

## 4. Mathematical foundations

Full definitions are in protocol §3–§4; this section states them and the relations the project relies on.

### 4.1 Setting

A configuration c (layout, initial pose, hidden factors z, distractor sequences, exploration script σ) is drawn from a known finite prior p(c). Dynamics are deterministic. The script σ fixes the exploration actions; running it in c produces the history h_T = (o₀, a₀, …, a_{T−1}, o_T) at a known query time T. An objective g ~ p(g) is drawn independently of c and the history. The agent chooses from a fixed bank A of open-loop action sequences of length H. For query state s_T and candidate a, y(s_T, a) ∈ {0,1}^K is a vector of declared binary outcome features and U_g : {0,1}^K → [0, 1] a utility.

### 4.2 Exact posteriors and Bayes decisions

With a_t(c) and o_t(c) the actions and observations produced by c's own script,

p(c | h_T) ∝ p(c) · ∏_{t<T} 1[a_t(c) = a_t] · ∏_{t≤T} 1[o_t(c) = o_t],   p(c | o_T) ∝ p(c) · 1[o_T(c) = o_T].

Information carried by actions and their consequences is included automatically. For an information set I ∈ {o_T, h_T, s_T}, the Bayes decision is a*_I(g) = argmax_{a∈A} E[U_g(y(s_T, a)) | I, g] with a fixed tie rule, and its expected decision value is V(I) = E_{c,g}[U_g(y(s_T, a*_I(g)))].

- **Expected value of memory**: EVM = V(h_T) − V(o_T) ≥ 0, because the current observation is part of the history. Realised per-instance differences can be negative.
- **Information-unavailable loss**: V(s_T) − V(h_T): what no agent acting on its history could recover.

### 4.3 Representations, budgets and regret

A persistent state m_t = f(m_{t−1}, a_{t−1}, o_t) is a function of the history. Its budget is the number of bits of **all** state carried between steps after a declared quantizer; floating-point dimensions are not a budget. Because m_T is a function of h_T, a Bayes-optimal readout on m_T can achieve at most V(h_T): any decision loss relative to the history Bayes policy is caused by what the representation discarded or by the readout. The regret of a method on an (instance, objective) pair is r = max_a U_g(y(s_T, a)) − U_g(y(s_T, â)), where â is the method's choice. **Normalized regret** divides r by the bank's utility range under s_T, max_a U_g − min_a U_g; it lies in [0, 1], is defined on the evaluation set (which is bank-informative) and equals r for binary utilities. The primary metric is mean normalized regret; raw regret is reported alongside.

### 4.4 Information requirements and competition

Computed by enumeration on the finite support (protocol §4):
- **Lossless storage** H(z): bits to store the hidden factors exactly (an expected-code-length quantity, not a fixed memory size).
- **Terminal decision classes**: the number of distinct Bayes decision vectors over objectives among query-time histories, without (R_term⁰) or with (R_term) the current observation as side information.
- **Sequential memory**: for step-by-step updates, exact minimisation is NP-hard in general (incompletely specified state machines; Pfleeger 1973), so E01 reports a lower bound from pairwise-incompatible prefixes and an upper bound from a valid equivalence, calling the value exact only when they coincide.
- **Predictive classes** R_pred: histories with identical distributions of future observations under every candidate.

**When predictive sufficiency implies decision sufficiency.** Call an outcome feature **observation-measurable** if, for each candidate a, it is a common function φ_a (the same for every history) of the observations that a produces over the candidate horizon, and of nothing else: not of the current observation and not of any other part of the history. More weakly, a set of features may have an identical conditional joint distribution, under every candidate, across all histories in the same predictive class; M1 checks this by enumeration. Under either condition, histories in the same predictive class have the same outcome distributions and the same Bayes decisions, so R_term⁰ ≤ R_pred, and an exactly observation-predictive state with a Bayes readout is decision-sufficient for every utility over those outcomes, consistent with Ni et al.'s implication results. **Dependence of an outcome on arbitrary historical information is not sufficient.** An outcome such as "door i open at end" may depend on a fact that the candidate's future egocentric views never show; then two histories in one predictive class can need different decisions, and even an exact predictive state loses value. E01 computes this loss exactly as the **predictive-insufficiency loss** V(h_T) − V(π), where π is the predictive class of the history.

Consequently:
- *Only for observation-measurable outcomes* (or feature sets meeting the weaker condition) must a decision gap in a learned predictive state come from approximation: limited capacity, data or coverage, loss weighting, or latent rather than observation targets. The primary investigation (H1–H3) uses utilities over such outcomes.
- For other outcomes a gap may reflect fundamental predictive insufficiency rather than approximation. These are kept as a separately reported diagnostic, not as evidence about approximation.

**Information competition.** Four quantities are distinguished:
- distractor **quantity** m;
- distractor **predictability**: how quickly the next distractor observation becomes predictable from the past;
- distractor **predictive information demand** D_dist: the excess of R_pred over a matched distractor-free support, which depends on the prediction horizon;
- persistent-state **capacity** B.

Predictability alone is not storage demand. A short periodic distractor is predictable and costs few bits, while two library entries that agree over the next H steps need not be distinguished at all, so library-entry entropy is not taken as the memory needed. Distractors raise R_pred by D_dist without raising the decision requirements. With a budget that admits a decision-preserving state but not a state that also predicts the distractors, a state can preserve decisions only by dropping predictable but irrelevant content, which a prediction loss penalises. This is the **information competition** E01 manipulates. Whether predictability can be varied independently of information demand is an M1 question; if it cannot, claims are restricted to information demand.

**Theoretical versus learned capacity.** These requirements describe time-indexed deterministic machines on the enumerated support. M1 exhibits a constructive witness (an explicit machine within the budget that achieves good decisions) for each capacity level used. A recurrent network with a quantized state may need more, or may not find such a solution by training; that is an empirical M2 question.

### 4.5 Failure taxonomy

| Failure | Measured by |
|---|---|
| 1. Never available | V(s_T) − V(h_T); history-identifiability attributes |
| 2. Observed but discarded | Fact probes (linear and nonlinear, several data sizes, memorisation controls) fail on identifiable facts; decodability is relative to the probe family |
| 3. Retained but not exploited | Facts decodable but regret high; fact-oracle readout isolates the readout |
| 4. Insufficient action coverage | Support diagnostics conditioned on local state and outcome-relevant transitions |
| 5. Evaluation artefact | Clone-vs-reset replay, source-state hashes, tie and informativeness reports |

Evidence age (steps between a fact becoming identifiable and the query) separates loss from limited capacity from overwriting by later updates. A further category sits between 1 and 2: evidence available in the history but **not reflected in future observations**, so that even an exact predictive state loses it. It is measured by the exact predictive-insufficiency loss (§4.4) and kept out of the primary investigation.

### 4.6 A minimal instance: the Round 6 diagnostic

Three independent bits x, y, n; queries n, x, y, x XOR y; all deterministic encoders to a 1- or 2-bit code; optimal per-query decoders. Optimising query accuracy with training-frequency weights (0.70, 0.25, 0.04, 0.01) spends the budget on the nuisance n: downstream accuracy over x, y, x XOR y is 1/2 with 1 bit and 2/3 with 2 bits, against 5/8–3/4 and 1 with uniform weights and 3/4 and 1 for a task-aware oracle (verified with exact arithmetic; specification in `research/experiments/E01/round6_diagnostic_spec.md`). This is a constructed problem, not evidence about neural representations; it shows the mechanism E01 tests and why uniform weighting is a mandatory baseline.

## 5. Hypotheses

Tested in M2/M3, not M1. The evaluation set contains instances that are history-identifiable for the decision, decision-dependent on history, bank-informative and in support, with utilities over observation-measurable outcomes (§4.4); instances using other outcomes are reported separately.

- **H1 (primary).** In a single primary cell (one distractor quantity, demand level, capacity, compact method and readout interface, selected on development evidence among cells with non-zero distractor demand, a binding capacity with a constructive witness and a non-empty observation-measurable evaluation set, and locked before confirmatory evaluation), the mean normalized regret of a compact quantized predictive state exceeds that of a learned full-history reference trained with the same objective by at least Δ_min (provisionally 0.05). The outcome is decided by an ordered decision table (§6.4): equivalent → rejected; detected and practically significant with agreement across seeds → supported; reliably negative → reversed (not supported; the reference is audited); anything else → inconclusive.
- **H2 (mechanism).** At fixed distractor quantity, the gap increases with distractor predictive information demand when capacity binds, more than it does when capacity does not bind (an interaction contrast). The gap at non-binding capacity is not assumed to vanish. Predictability is tested separately only if it can be varied at fixed demand. Relevant-fact decodability is reported in the same cells; if the gap exists while decodability is at ceiling, the failure is reclassified as retained but not exploited. Manipulated factors give causal effects within the environment; the decodability–regret link is correlational.
- **H3 (resistance).** The gap survives a stronger readout, balanced target weighting, longer predictive horizons, diverse action-conditioned auxiliary predictions, a memory-augmented forward–backward representation (or documented incompatibility), a counterfactual contrastive objective if compatible, and latent-change inverse dynamics, each with a declared and fair tuning budget. If any of these makes the gap equivalent to zero, the failure is attributed to that factor.
- **H4 (conditional).** A new learning mechanism is designed only if H1–H3 leave a robust unresolved failure and an adversarial prior-art review does not explain it.

## 6. E01 experimental design

Detailed specification: [protocol v0.2.3](experiments/E01/protocol.md).

### 6.1 Instrument

- Custom MiniGrid environment (minigrid 3.3.0) with egocentric 7×7 views (symbolic for debugging, 56×56 RGB for validation); mission strings, absolute direction, full renders and privileged fields excluded and asserted absent.
- Finite hidden-factor generator with configurable relevant evidence load, distractor quantity, distractor predictability, distractor predictive information demand (deterministic sequences by default) and persistent-state capacity; which of these can be varied independently is established in M1.
- Declared outcome features classified by observation measurability; the primary investigation uses observation-measurable outcomes.
- Finite library of observation-independent exploration scripts, so exact posteriors are computable for every evaluation instance.
- Fixed open-loop candidate bank (provisionally 64 sequences of length 10), independent of hidden state and future objective; random and structured goal-independent banks compared during development only.
- Outcome features computed from the simulator; objectives withheld from pretraining; splits by configuration groups with untouched confirmatory and held-out objective/feature splits.

### 6.2 Controls

Stock MemoryEnv as a positive memory control; a non-memory control where all relevant facts are visible at query time; exact oracles (current-observation Bayes, history Bayes, predictive-class Bayes, privileged candidate oracle); constructive capacity witnesses; leakage tests against policy-specific baselines; support diagnostics; replay and hash checks; the Round 6 diagnostic.

### 6.3 Baselines (M2)

Current observation only; recurrent reconstruction; one-step latent prediction with anti-collapse; multi-step action-conditioned latent prediction; diverse action-conditioned auxiliary predictions with balanced weighting; learned full-history reference with the same objective; privileged oracle; random frozen encoder; fact-oracle readout; memory-augmented forward–backward representation (or documented incompatibility); a high-capacity compact model with the same architecture and objective (B10, an architecture-matched control whose regret is not assumed to be zero); and a budget-matched fact- or decision-supervised compact model (B11, a **privileged-supervision diagnostic**, not an objective-free baseline). Each method's supervision, including any overlap between auxiliary targets and outcome features, is reported.

**Recorded M2 requirements** (protocol §8; not implemented): constructive evidence that each capacity level permits good decisions in principle; B10 and B11 as above; a precise definition of balanced prediction weighting, including any privileged information used to identify distractors or relevant targets; fair, explicitly reported tuning budgets; full-text review of LRC-JEPA and MEMAUDIT; a defined seed-aggregation method; and a declared readout interface (state only, or state plus current observation) consistent with the information-budget analysis.

### 6.4 Evaluation and statistics

Mean normalized regret on the evaluation set (utilities over observation-measurable outcomes) is the primary metric. The predictive-insufficiency diagnostic on other outcomes is reported separately. There is one pre-declared primary comparison (H1 in one locked cell), Holm correction for secondary contrasts and equivalence tests for claims that a gap closed.

Five quantities are kept distinct (protocol §9):

| Quantity | Provisional value |
|---|---|
| Minimum scientifically meaningful effect Δ_min | 0.05 normalized regret |
| Statistical detection criterion | one-sided 95% lower bound of the paired gap > 0 |
| Practical significance criterion | point estimate ≥ Δ_min |
| Equivalence margin ε_eq | Δ_min (90% interval within ±ε_eq) |
| Planning effect size δ_plan | 0.10 |

**Decision table**, evaluated in order:
1. Equivalent → rejected.
2. Lower bound > 0, point estimate ≥ Δ_min and the same sign in every seed → supported.
3. Upper bound < 0 and not equivalent → reversed: not supported, and the reference model is audited.
4. Anything else → inconclusive.

**Power.** Because every criterion thresholds the same estimate, the full rule has only about 50% power when the true gap equals Δ_min, whatever the sample size; E01 does not claim 80% power there.
- At δ_plan = 0.10 and worst-case per-instance variance 1, about 619 independent instances give 80% power for the full rule.
- An equivalence conclusion at a true zero needs about 3,426.
- Clustering and the seed-sign requirement lower power further. Final sizes are set from development variance by simulating the complete rule.

**Seeds and uncertainty.** Seeds share configuration groups. A bootstrap over groups, common to all seeds, gives the interval for the seed-averaged gap; seeds are treated as fixed and per-seed results are reported. The primary cell, thresholds, sample sizes and analysis code are locked by commit before confirmatory data are accessed.

### 6.5 Infrastructure versus scientific contribution

| Layer | Milestone | Status as evidence |
|---|---|---|
| Validated instrument: environment, exact oracles, information requirements, controls | M1 | Infrastructure. Establishes that the experiment can answer its questions; not evidence of representation failure; publishable only as a supporting artifact unless independently significant. |
| Evidence of representation failure or sufficiency | M2–M3 | A scientific finding if pre-registered tests pass; may be positive or negative. |
| Characterised mechanism surviving known remedies and prior-art comparison | M3 | Candidate contribution. |
| New learning mechanism | M4 | Candidate contribution only after adversarial review. |

## 7. Long-term research trajectory

The programme is intended to be cumulative. Each stage begins only when evidence from the previous stage justifies it; any stage may be revised or abandoned.

| Stage | Question | What carries forward from earlier stages | Entry condition |
|---|---|---|---|
| S1 | Do compact predictive states retain delayed evidence needed for decisions with objectives withheld? (E01) | — | Current |
| S2 | Persistent predictive states: what persists across episodes and how memory is consolidated | Failure taxonomy, information-requirement measures, evidence-age analysis | A robust, characterised S1 result |
| S3 | Multimodal predictive states | Capacity-competition analysis extended to modalities with different predictability | S2 mechanism needs or benefits from more than one modality |
| S4 | Latent reasoning and planning over predictive states | Decision-value evaluation of states; candidate-bank and oracle methods | States whose decision value is established in S1–S3 |
| S5 | Continuous autonomous intelligence in long-lived interactive or embodied systems | Validated components and outside validation | Validated earlier stages |

Streaming assistants remain an application, not the research problem. Cross-world transfer and selective invariance remain possible extensions.

## 8. Potential contributions and publication opportunities

None is established. The possible outcomes of E01 map to different kinds of contribution:

| Outcome | Possible contribution | Possible form, if the publication-readiness gate (§9.2) is passed |
|---|---|---|
| H1 and H2 supported; gap survives H3 controls | A characterised mechanism by which predictive objectives lose delayed decision-relevant evidence under capacity competition | Candidate peer-reviewed paper |
| H1 supported but closed by a simple control (e.g. uniform weighting) | A rigorous diagnostic or negative result identifying the cause | Candidate for a venue judging soundness, or a technical report |
| H1 rejected | Evidence that objective-agnostic predictive pretraining retains delayed evidence in this regime | Technical report or part of a larger paper; informs S2 |
| Instrument only | Exact-oracle evaluation methodology | Supporting artifact; standalone only if independently significant |
| M4 mechanism | A learning mechanism | Candidate paper only after adversarial prior-art review |

No conference, journal, deadline or number of papers is selected.

## 9. Publication strategy

Peer-reviewed publication is an explicit long-term objective. Publication follows from substantive, defensible scientific findings; it does not drive the experiments, and engineering milestones are not published for their own sake.

### 9.1 When to assess

After each substantive scientific milestone (typically M3 onwards), record a publication-readiness assessment in `research/reviews/`. Possible outcomes: not publishable yet; suitable for a preprint, technical report or non-archival workshop; candidate for a peer-reviewed venue. Infrastructure milestones such as M1 are not assessed for publication on their own, though a validated instrument may become a supporting artifact.

### 9.2 Publication-readiness gate

A candidate for peer-reviewed submission must satisfy all of the following, each recorded with evidence:

1. **Significance and originality.** A clearly stated contribution that is more than reproduction, integration or a renamed known effect.
2. **Verified prior-art comparison.** Closest work compared in full text, with citations and versions checked against primary sources; no novelty claim based on not finding an identical paper.
3. **Mathematical and experimental validity.** Quantities well defined; claims follow from the analysis; leakage, coverage and evaluation artefacts controlled.
4. **Baselines, ablations and uncertainty.** Strong, fairly matched baselines including simple ones (e.g. uniform target weighting); ablations isolating each claimed component; pre-declared primary comparison; uncertainty across configurations and seeds reported honestly, with equivalence tests for null claims.
5. **Reproducibility and artifacts.** Code, configurations, seeds, data manifests and exact commands sufficient to reproduce every reported number; artifacts prepared for release when the venue permits (any release itself requires owner approval).
6. **Limitations and negative results.** Failed hypotheses, inconclusive results and scope limits reported, not omitted.
7. **Independent human scientific feedback** where available (e.g. researchers outside the project), in addition to AI-assisted review.
8. **Venue selection** justified by the contribution's type and audience (§9.3).
9. **Authorship, integrity and AI-assistance disclosure.** Authorship follows substantive intellectual contribution and responsibility; AI tools are not authors; the owner is responsible for all content. AI assistance (e.g. Claude, ChatGPT) is disclosed as the venue's current policy requires, and the repository's review and decision records preserve which contributions were AI-assisted. No fabricated or unverified results, citations or claims.
10. **Explicit owner approval** before any submission, including preprints and workshop papers.

### 9.3 Venues and publication types

Candidate venues, depending on the eventual contribution: ICLR, ICML and NeurIPS (machine learning conferences); TMLR and JMLR (machine learning journals); RLC (reinforcement learning); CoRL and RSS (robot learning, relevant only to embodied contributions in later stages). Venues that judge submissions mainly on soundness rather than perceived novelty may suit rigorous negative or diagnostic results.

Publication types are distinguished:
- **Peer-reviewed archival publications**: main-track conference papers and journal articles.
- **Non-archival workshop submissions**: peer feedback without archival status; they may limit or permit later archival submission depending on the venue.
- **Preprints** (e.g. arXiv): public but not peer-reviewed.
- **Technical reports**: project documents, not peer-reviewed.

Each venue's current call for papers must be checked at selection time for archival status, page limits, anonymity and preprint rules, dual-submission rules, artifact expectations and AI-use policy. These change between years and are not assumed from memory.

### 9.4 Avoiding fragmentation and unsupported claims

One coherent contribution per paper. A single finding is not split across submissions to increase their number, and the same work is not submitted to overlapping archival venues. Claims are limited to what the evidence supports, with prior art credited explicitly.

Venue and deadline are not selected in advance; venue policies and submission requirements are checked when a contribution approaches publication readiness. Owner approval is required for every public manuscript release: preprints, workshop papers, conference papers and journal articles.

### 9.5 Incremental scientific writing

Publication-quality material is developed alongside the research, not reconstructed after experiments end. The research record maintains:
- verified bibliographic references (literature register), and a BibTeX bibliography once a manuscript or technical report needs one;
- mathematical formulations and derivations, with their assumptions;
- explicit hypotheses and assumptions;
- reproducible experimental methods, with exact commands and configurations;
- versioned results, tables and figures, each traceable to a commit, configuration and seeds;
- negative findings and limitations;
- clear labels separating established knowledge, hypotheses, experimental evidence and original contributions.

**Record vs. manuscript.** The research record (charter, decision log, protocols, results, reviews) is complete and chronological. A manuscript is concise and selective: it presents the contribution and the evidence needed to support it, and does not automatically include every intermediate experiment. Material omitted from a manuscript stays in the record.

**LaTeX.** Scientific manuscripts are written in LaTeX, created only when enough verified material exists to justify one, normally at a publication-readiness assessment (§9.1). No speculative manuscripts are created for the long-term stages S1–S5.

## 10. Feasibility and resources

- **Hardware.** An Apple M1 laptop (8 GB) and a Linux machine with a Pascal-generation 4 GB GPU. Recent PyTorch builds no longer support Pascal GPUs, so GPU use in M2 needs a verified compatible version or CPU; the GPU driver state must be checked first.
- **M1 (CPU only).** No neural training. Costs are exact enumeration over the configuration support, per-candidate clone-and-replay, and the information-requirement computations. All must be profiled; enumeration size and the sequential-memory bounds may limit evidence load. The Round 6 diagnostic enumerates 65,536 encoders and is trivial.
- **M2 (provisional ceiling).** At most 1M parameters and 100k training transitions; a pilot ceiling of 4 GPU-hours or 12 CPU-hours. 100k 56×56 RGB frames take about 0.94 GB as uint8; symbolic observations far less. Outcome labels come from symbolic simulator state without rendering.
- **Scale relative to prior work.** CLWM reports about 24 A100-hours per run and Jeen et al. about 20 A100-hours per forward–backward run (about 65 GPU-days overall). E01 is deliberately far smaller; a forward–backward baseline at MiniGrid scale must be profiled before it is committed to.
- **Constraints.** No paid compute, large-scale pretraining, paid APIs or cloud infrastructure without explicit owner approval and a cost cap. Dependencies are added only for a demonstrated need.

### 10.1 Provisional effort estimate

Uncalibrated estimates of focused working days for one researcher with AI assistance, to be re-estimated after M1 profiling. Only M1 is an executable commitment, and only once the owner authorises it; later stages are conditional on evidence and owner decisions.

| Stage | Nature | Provisional effort |
|---|---|---|
| M1 instrument validation (generator, exact inference, oracles, information requirements, witnesses, controls, Round 6, tests, report) | Executable commitment on authorisation | 15–25 working days |
| M1 bounded fallback (one simplification or alternative environment), if gate 6 fails | Conditional | up to 10 further working days, then owner review |
| M2 baselines and development runs | Conditional on reviewed M1 gate and owner approval | 20–35 working days |
| M3 confirmatory analysis and diagnosis | Conditional | 10–20 working days |
| M4 mechanism, M5 external validation | Conditional on robust unresolved failure | Not estimated |
| S2–S5 | Long-term conditional ambitions | Not estimated; each needs its own proposal |

## 11. Risks, alternative explanations and rejection criteria

| Risk or alternative explanation | How E01 addresses it | Consequence |
|---|---|---|
| Evidence was never available | Exact history posterior; information-unavailable loss | Excluded from the evaluation set; not a representation failure |
| Action coverage, not representation | Support diagnostics; out-of-support analysis | Diagnose data before changing methods |
| Weak readout | Readout ladder; fact-oracle readout; H3(a) | Reclassified as not exploited, or attributed to readout |
| Capacity never binds | Information-requirement reports; M1 gate 6 | Bounded fallback (§11.1) if competition cannot be created |
| Outcomes not observation-measurable, so even an exact predictive state is decision-insufficient | Per-feature measurability check; exact predictive-insufficiency loss; H1–H3 restricted to observation-measurable outcomes | Gaps on other outcomes reported as predictive insufficiency, not approximation |
| Predictability confounded with distractor information demand | D_dist measured separately; predictability tested only at fixed D_dist | Claims restricted to information demand if the two cannot be separated |
| Budget usable in theory but not by a learned model | Constructive witness in M1; B11 budget-matched supervised diagnostic and B10 high-capacity control in M2 | Gap attributed to learnability or architecture, not to the predictive objective |
| Acceptance rule underpowered at Δ_min | Power computed for the complete rule; planning effect δ_plan; simulation from development variance | Underpowered results labelled exploratory |
| Remedies under-tuned (strawman controls) | Equal, reported tuning budgets | Unequal tuning invalidates an H3 "survives" claim |
| Overwriting rather than capacity | Evidence-age attribute | Separate mechanism reported |
| Loss weighting (Round 6 mechanism) | Uniform weighting baseline; H3(b) | Gap attributed to weighting; uniform weighting is a baseline, not a contribution |
| Choice of predictive target | Observation-predictive vs. latent-predictive baselines | Reported as such |
| Representation collapse | Anti-collapse controls; rank monitoring | Run invalid if collapsed |
| Evaluation artefacts or leakage | Replay and hash checks; tie and informativeness reports; leakage baselines | Blocks the run |
| Seed and configuration variance | Paired design; equivalence tests; per-seed reporting | Inconclusive results reported as such |
| Crowded prior art | Full-text comparisons; positioning revisited at each assessment | Contribution may narrow or not materialise |
| Instrument intractable | M1 profiling; bounds rather than exact minima | Scope of factors reduced, with reasons recorded |
| Scope creep | Stage entry conditions; owner gates | Later stages wait for evidence |

**Rejection criteria.** H1 is rejected when the paired gap in the primary cell is equivalent to zero within ±ε_eq; a reliably negative gap is reported as reversed and triggers an audit of the reference; other non-supporting results are inconclusive (§6.4). A gap that any H3 control makes equivalent to zero is attributed to that control. If all models, including the full-history reference, fail, the experiment is revised rather than taken as evidence for a new method. If M1 cannot construct information competition, the bounded fallback applies.

### 11.1 Bounded fallback if information competition cannot be established

1. Diagnose and record which assumption failed (for example: distractors cannot add predictive demand without changing decision requirements; no decision-preserving machine fits below the predictive requirement; no observation-measurable utility family; enumeration intractable).
2. Consider at most one controlled simplification or alternative environment aimed at that assumption, such as an observation overlay for distractors, fewer hidden factors, a shorter horizon, or a non-MiniGrid gridworld with the same oracle definitions, and repeat the M1 gate.
3. If that fails, or the change would alter the research question, stop and seek owner review before expanding scope.

## 12. Governance and approval gates

| Milestone | Content | Gate | Approval |
|---|---|---|---|
| M0 | Preliminary selection | Complete; not a novelty claim | Done |
| M1 | Instrument validation, CPU only, Round 6 diagnostic | Protocol §10, with bounded fallback (§11.1) | Owner authorises implementation; independent review of the gate |
| M2 | Baselines under matched resources | Reviewed M1 gate; thresholds reviewed against development evidence; hardware verified; full-text comparisons (five done 2026-12-09; LRC-JEPA and MEMAUDIT outstanding; revisited if new work appears); recorded M2 requirements (§6.3) | Owner |
| M3 | Diagnosis of representation, predictor and readout failures | Pre-registered H1–H3 analysis; confirmatory split untouched until thresholds are locked | Owner |
| M4 | Learning mechanism, only if a robust unresolved failure remains | Adversarial prior-art review | Owner |
| M5 | Validation beyond the toy environment | Scope decision | Owner |
| P | Publication readiness | §9.2 | Owner approves any public release |

The owner approves scientific scope, confirmatory protocols, milestone transitions, any publication or release, and merging the research foundation. Implementation agents report evidence; independent reviewers challenge it; no agent changes scope or claims novelty on its own. Decisions are recorded chronologically in the decision log.

**Research continuity.** [`research/NEXT.md`](NEXT.md) is a short next-action record: the reviewed commit it amends, document versions, what is and is not authorised, the next action and the first step of the next milestone. It is updated with every amendment so that a fresh agent can resume from the repository alone, starting from NEXT.md, this proposal and the decision log.

## 13. Open questions

Questions that M1 itself is designed to answer:
- whether distractor predictive information demand can be raised without raising decision requirements, and whether predictability can be varied independently of demand and of quantity in MiniGrid;
- whether exact enumeration and the sequential-memory bounds stay tractable and informative at useful evidence loads (the support will need to factorise over the separable distractors);
- whether binding capacity levels with a constructive witness exist below the predictive requirement;
- how informative the candidate banks are;
- which outcome features are observation-measurable (the condition for R_term⁰ ≤ R_pred), and whether a useful utility family remains over them;
- how many distinct evaluation instances and configuration groups the enumerable support provides against the planning figures;
- whether 56×56 RGB keeps every hidden attribute distinguishable.

Questions for later milestones:
- the readout interface (state only, or state plus current observation) and hence which terminal decision count applies;
- the form of the forward–backward baseline (frozen-state probe or closed-loop evaluation) and its cost at MiniGrid scale;
- the definition of balanced prediction weighting and the tuning budgets;
- Δ_min, δ_plan, the primary cell, sample sizes and seeds after development evidence;
- whether a learned recurrent model can use budgets that time-indexed machines can (B10, B11);
- full-text review of LRC-JEPA and MEMAUDIT;
- Ni et al.'s appendix proofs and the code of CALI, CLWM and LATER (not released in the papers) have not been audited.

## Selected references

Full entries and check levels are in the [literature register](literature_review.md).

- Barreto et al., Successor Features for Transfer in RL, arXiv 1606.05312.
- Grimm et al., The Value Equivalence Principle for Model-Based RL, arXiv 2011.03506.
- Hewitt & Liang, Designing and Interpreting Probes with Control Tasks, arXiv 1909.03368.
- Jeen, Bewley & Cullen, Zero-Shot RL Under Partial Observability, RLC 2025, arXiv 2506.15446.
- Li & Song, Invariance Is Not Enough (CALI), arXiv 2612.07779.
- Littman, Sutton & Singh, Predictive Representations of State, NeurIPS 2001.
- Ni et al., Bridging State and History Representations, ICLR 2024, arXiv 2401.08898.
- Pfleeger, State Reduction in Incompletely Specified Finite-State Machines, IEEE Trans. Computers, 1973.
- Poupart & Boutilier, Value-Directed Compression of POMDPs, NIPS 2002.
- Subramanian et al., Approximate Information State, arXiv 2010.08843.
- Touati & Ollivier, Learning One Representation to Optimize All Rewards, arXiv 2103.07945.
- Xu et al., A Theory of Usable Information Under Computational Constraints, arXiv 2002.10689.
- Zheng et al., Learning State Representations from Random Deep Action-conditional Predictions, NeurIPS 2021.
- Zhou & Zhang, Counterfactual World Models under Partial Observability (CLWM), arXiv 2609.05834.
- Zhou et al., LATER, arXiv 2611.25671.
