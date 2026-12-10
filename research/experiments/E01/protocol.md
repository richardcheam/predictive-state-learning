# E01 — Do compact predictive states preserve information needed for delayed decisions?

Version: **0.2.3 (draft, 2026-12-10)**. Supersedes v0.2.2 (commit `b727a1c`), v0.2.1 (commit `28b2ec0`), v0.2 (commit `47d1592`) and v0.1 (commit `3e0b37d`); see §11 for what changed and why.

Status: **approved by the owner on 2026-12-10 (foundation commit `72313a6`, merged as `027b670`); CPU-only M1 implementation is authorised**; M1 was executed on `research/m1-instrument` (superseded) and completed on `research/m1-clean`, within this protocol. M2, neural training, new learning mechanisms and paid compute are not authorised. All numerical values marked *provisional* are design defaults, not agreed thresholds; they are revised with recorded reasons after development evidence and locked before any confirmatory data are accessed.

## 1. Scope and claim types

E01 studies **delayed objectives with within-episode memory**: an agent explores a partially observed room, the objective is sampled only after the exploration history ends, and the agent must choose among fixed candidate action sequences. E01 does **not** test cross-episode persistence, continual learning or objectives that change during an episode.

The claims E01 can support are limited to the first three types below:

| Type | Meaning | In E01 |
|---|---|---|
| T1 | Objective withheld during representation pretraining: no objective, utility or outcome label enters encoder or recurrent-state training. | Yes, for all experiments |
| T2 | Compositional utilities over known outcome features: the readout is trained on a declared set of outcome features; held-out utilities are new functions of those same features. | Yes |
| T3 | Transfer to new outcome features with limited probe supervision: a held-out outcome feature is learned from k labelled examples by a probe on the frozen state. | Yes |
| T4 | Genuine zero-shot objective generalisation: new outcome semantics with no supervision. | **No.** No readout is required to predict outcome semantics it has never been given a way to learn. |

T2 is a test of the readout and the representation together, not of representation generalisation alone. It is a solved case when outcome prediction is accurate and utilities are linear in features (successor-feature argument). Non-additive utilities (e.g. "X and not Y") need **joint** predictions of the outcome features they use, not independent marginals; the readout must output a joint distribution over those features per candidate, or the utility family must be restricted to functions computable from marginals, declared in advance.

## 2. Environment and hidden-factor generator

Pinned MiniGrid/Gymnasium versions (minigrid 3.3.0 requires Python ≥ 3.11). A small custom environment over existing MiniGrid mechanics; stock layouts are not sufficient because exact inference needs an explicit generator.

**Configuration.** A configuration c = (layout ℓ, initial agent pose, hidden factors z, distractor initial state d₀, exploration script σ) is drawn from a known finite prior p(c). The support of p must be small enough for exact enumeration (§3); its size is reported.

**Hidden factors.** z = (z₁, …, z_n), each with a finite domain (e.g. door state ∈ {open, closed, locked}; colour of the object in an alcove). n is the **relevant evidence load**. Factors are observable only through egocentric observations and the consequences of actions.

**Distractors.** m decision-irrelevant dynamic elements visible in the egocentric view, occupying dedicated cells that the agent cannot enter or interact with, that do not occlude other cells, and whose state affects no dynamics, outcome feature or utility. If in-world cells cannot stay in view along the exploration scripts, a declared observation overlay is an acceptable implementation; M1 records which is used.
- *Phase 1 (default): deterministic distractor sequences.* Each distractor follows a sequence drawn from a finite library Λ with a uniform prior over library entry and phase; the entry and phase are part of c and enumerated.
- *Phase 2 (optional): stochastic distractors* (e.g. a Markov chain whose transition is replaced by a uniformly random colour with probability ε). Allowed only if the exact inference rule in §3 for stochastic distractors is implemented and matches explicit enumeration of noise realisations on small instances.

Four distractor-related quantities are kept distinct (v0.2.3):
- **Distractor quantity** m: the number of distractor elements.
- **Distractor predictability**: the mean over steps of the conditional entropy of the next distractor observation given past observations, computed exactly from the generator. For deterministic sequences it is non-zero only while the library entry and phase are not yet identified, so it measures how quickly distractors become predictable, not how much must be stored to predict them.
- **Distractor predictive information demand** D_dist = R_pred − R_pred^{free}, where R_pred^{free} is computed on the matched distractor-free support (the same configurations with distractor cells held constant) and R_pred is defined in §4. It is the number of bits by which distractors increase the query-time predictive classes over the candidate horizon H, and it depends on H: two library entries whose next-H-step observations coincide under every candidate are not distinguished. It is not assumed equal to the entropy of library entry and phase, which is reported separately. A sequential version has the bound issue described for R_seq in §4.
- **Persistent-state capacity** B (§4).

Whether predictability can be varied independently of information demand, and both independently of m, in MiniGrid is an M1 question. If predictability and demand cannot be separated, E01 claims are stated in terms of D_dist only, and no effect is attributed to predictability as such.

**Observations.** Encoder input is the egocentric 7×7 view only: symbolic encoding for debugging, 56×56 RGB (8 px tiles) for validation. Excluded and asserted in tests: `mission`, absolute `direction`, full-grid renders, simulator coordinates, object IDs, `info` fields and any privileged metadata. Action history is allowed subject to §5. Mission-dependent reward and termination are disabled.

**Episode.** Exploration of fixed length T, then query: objective g ~ p(g), independent of c and of the history; then evaluation of the candidate bank from the query state s_T.

## 3. Information sets and oracles

Let h_T = (o₀, a₀, …, a_{T−1}, o_T) be the history and o_T the current observation. For an information set I, let p(c | I) be the exact posterior under the generator and exploration policy.

**Exact inference.** Assumptions: (i) a known finite prior p(c); (ii) deterministic agent dynamics and a deterministic observation function given c and, for Phase 2, the distractor noise realisation ξ; (iii) for evaluation instances, an observation-independent exploration script σ from a finite library, which is part of c (a script with internal randomness includes its seed in σ, so σ fixes the action sequence); (iv) distractors satisfy the separability conditions in §2; (v) the query time T is fixed and known. Let a_t(c) denote the action that the script in c takes at step t, and o_t(c) the observation produced by running that script in c. Under (i)–(v) with deterministic distractors,
p(c | h_T) ∝ p(c) · ∏_{t<T} 1[a_t(c) = a_t] · ∏_{t≤T} 1[o_t(c) = o_t].
Both factors are required: a configuration is consistent only if its own script produces the observed actions **and** running that script in it produces the observed observations. Replaying the observed actions in a configuration whose script would have acted differently is not a valid consistency test. Information conveyed by actions and their consequences (a blocked forward move, a successful toggle, a carried object drawn in view) is included automatically; visibility masks are recorded but are not the inference rule. With Phase 2 stochastic distractors, the observation factor becomes 1[non-distractor cells consistent] · P(distractor observations | c), and under (iv) the second term is computed exactly by a forward filter over the distractor chain instead of enumerating ξ; this must match explicit enumeration of ξ on small instances. Brute-force enumeration over the support of p(c) (and of ξ for Phase 2) is the reference; any faster procedure must match it exactly on an audit set. For an observation-only policy whose randomness is not part of c, the action factor is replaced by π(a_t | o_{0:t}); it is identical for all configurations consistent with the observations and cancels, but it must be the policy's own probability, not an indicator of replay success.

The current-observation posterior is p(c | o_T) ∝ p(c) · 1[o_T(c) = o_T]: each configuration, including its script, determines exactly one query-time observation, so no separate sum over histories is needed. This holds only when the exploration policy class is finite and part of c. **M1 evaluation instances therefore use a finite library of observation-independent exploration scripts σ** with known prior. Other exploration policies (e.g. random) may generate training data later, but are not used for exact-oracle evaluation instances unless their posterior is shown to be exact.

**Outcomes and utilities.** For candidate a and query state s, y(s, a) ∈ {0,1}^K is a vector of declared binary outcome features computed from the simulator over the candidate horizon (e.g. "door i open at end", "agent adjacent to object of colour j"). Utility U_g : {0,1}^K → [0, 1].

**Observation-measurable outcomes** (v0.2.3). Let o^a_{T+1:T+H} be the egocentric observations produced by running candidate a from the query state. Outcome feature k is **observation-measurable** if, for every candidate a, there is a single function φ_{a,k}, the same for all histories, with y_k(s_T, a) = φ_{a,k}(o^a_{T+1:T+H}) on the whole support. The function may not depend on o_T or any other part of the history. A set F of features that is not measurable in this sense may still satisfy the weaker condition that, within every predictive class (§4), all histories induce the same conditional **joint** distribution of (y_k)_{k∈F} under every candidate; identical per-feature marginals are not enough for non-additive utilities. The strict condition is checked by enumeration in M1 for each (feature, candidate) pair; the weaker condition is checked for each (feature set used by a utility family, candidate, predictive class). Dependence of an outcome on arbitrary historical information is not sufficient for either. Features meeting the strict condition form the set Y_obs; feature sets meeting only the weaker condition are listed separately; all others are **predictively non-measurable**.

Utilities over Y_obs only are used for the primary approximation-failure investigation (H1–H3). Utilities using other features are retained as a separately reported diagnostic of fundamental predictive insufficiency (below and §4), not as evidence about approximation.

**Bayes policies.** With candidate bank A and a fixed deterministic tie-break (lowest index),
a*_I(g) = argmax_{a∈A} E[ U_g(y(s_T, a)) | I, g ].

| Oracle | Information set | Role |
|---|---|---|
| Current-observation Bayes policy | o_T | Analytical value of acting without memory |
| Observation-history Bayes policy | h_T | Analytical ceiling for any agent using only its history |
| Privileged simulator-state candidate oracle | s_T | argmax_a U_g(y(s_T, a)); ceiling given the candidate bank |
| Learned full-history reference | h_T, through a learned model with no persistent-state bottleneck (attention or similar over all step embeddings), trained with the **same** pretraining objective as the compact model | M2 baseline; separates loss from compressing history into a persistent state from loss due to the objective |
| Fact-oracle readout | true relevant factors z plus o_T, fed to the same readout family | M2 baseline; isolates readout failure |

The first three are exact instrument components computed in M1. The last two are learned and belong to M2.

**Expected decision value.** V(I) = E_{c, g}[ U_g(y(s_T, a*_I(g))) ], with the same prior, candidate bank, utilities and tie rule for every information set.

**Expected value of memory.** EVM = V(h_T) − V(o_T). Because o_T is part of h_T, EVM ≥ 0 under a consistent prior (value of information is non-negative in expectation). The **realised** per-instance difference U_g(y(s, a*_{h})) − U_g(y(s, a*_{o})) can be negative and is not assumed otherwise. The information-unavailable loss is V(s_T) − V(h_T).

**Predictive-insufficiency loss** (v0.2.3). Let π(h_T) be the predictive class of h_T (§4). The Bayes policy on the information set π(h_T) acts on p(c | π(h_T)), the prior restricted to histories in that class; its value V(π) satisfies V(π) ≤ V(h_T). The exact predictive-insufficiency loss is V(h_T) − V(π). It is zero whenever every utility uses only features in Y_obs or a feature set satisfying the weaker condition above, and it is what an exactly observation-predictive state with a Bayes readout would lose. It is computed by enumeration in M1 and reported per utility family. It is a reported quantity, not a gate.

**Instance attributes** (recorded separately; not mutually exclusive strata):
- *History identifiability*: for each factor z_i, and for the decision-relevant outcome vector, whether p(· | h_T) is degenerate.
- *Current-observation identifiability*: the same under p(· | o_T).
- *Decision dependence on history*: whether a*_{h}(g) ≠ a*_{o}(g), and the conditional EVM given (o_T, g).
- *Candidate-bank informativeness*: whether max_a U_g − min_a U_g > 0 under s_T, and the number of optimal ties.
- *Candidate support* (§5).
- *Evidence age*: for each decision-relevant factor, the number of steps between the time it became history-identifiable and the query. This separates loss from limited capacity from loss through later updates overwriting earlier evidence.
- *Outcome measurability*: whether the utility uses only features in Y_obs, features meeting the weaker distributional condition, or predictively non-measurable features (above).

Exact oracle checks validate the instrument. **They are not evidence of neural representation failure.**

## 4. Information requirements and capacity

Computed from the generator by enumeration on the finite support and reported for each factor level. These quantities describe the constructed task; none of them is a general lower bound on the memory of a learned recurrent network.
- **Lossless storage**: H(z), and H(z | o_T) with the current observation as side information. Entropy bounds the expected length of a variable-length lossless code; it is not a fixed-size memory requirement.
- **Terminal decision classes**: the number of distinct Bayes decision vectors (a*_{h}(g))_{g∈G}, with the declared tie rule, among query-time histories. Two variants are reported, matching the two possible readout designs (M2 must declare which it uses): R_term⁰ = log₂ of that number over all histories, when the readout sees only the persistent state; and R_term = log₂ max over o_T of that number among histories ending in o_T, when the readout also receives the current observation as side information. These count exactly what must be distinguishable at query time to preserve exact Bayes decisions with that tie rule on the enumerated support; tolerating near-optimal decisions or a different tie rule can need fewer classes.
- **Sequential memory (bounds, not an exact minimum)**: a recurrent state is updated step by step before the rest of the history is known. On the finite support, the histories reachable from different prefixes differ, so the relation "two prefixes agree on every continuation they share" is a compatibility relation, not an equivalence (it is not transitive), and finding the exact minimum number of states is the minimisation of an incompletely specified state machine, which is NP-hard in general. E01 therefore reports bounds for time-indexed deterministic machines:
  - *Lower bound* L_t: the size of a set of prefixes at step t that are pairwise incompatible (some shared continuation leads to different terminal decisions), found greedily (any such set gives a valid bound); at t = T, with the state read after o_T, it equals the R_term⁰ count. Any exactly decision-preserving deterministic machine needs at least max_t L_t states.
  - *Upper bound* U_t: the number of classes under the equivalence "identical sets of feasible continuations and identical terminal decisions on each"; a machine with U_t states at step t achieves exact decisions.
  R_seq is reported as the interval [log₂ max_t L_t, log₂ max_t U_t] and called exact only if the bounds coincide. The bounds apply to time-indexed machines; a time-invariant recurrent network may need more states than the upper bound (e.g. to track time), so the lower bound remains valid for it and the upper bound does not. None of these is a bound for approximate decisions, randomised codes or unquantized real-valued states. Whether the bounds are tractable and informative at useful sizes is an M1 question.
- **Predictive classes**: R_pred = log₂ of the number of query-time history classes with identical distributions of future observations under every candidate over horizon H (a valid equivalence, since it is defined by a function of the history). **Condition (v0.2.3):** if every outcome feature used by the utilities is observation-measurable (§3: a common function of the candidate's future observations only, not of o_T or other history), or the feature set satisfies the weaker joint-distribution condition of §3, then histories in the same predictive class have the same outcome distributions and hence the same Bayes decisions, so R_term⁰ ≤ R_pred and an exactly observation-predictive state with a Bayes readout loses no decision value. Without the condition this fails: an outcome that depends on history not reflected in future observations can differ between histories in one predictive class, and the predictive-insufficiency loss (§3) can be positive. For the R_term variant (the readout also receives o_T), the comparison is with predictive classes refined by o_T; φ remains a function of future observations only. Distractors raise R_pred by D_dist (§2) without raising the decision counts; this difference is the intended **information competition**. A sequential version of R_pred has the same bound issue as R_seq.

**Persistent state budget.** Floating-point dimensions are not a budget. The budget is B = Σ (dimensions × bits per dimension) over **all** state carried between steps (recurrent hidden state, frame stacks, any buffers), after a declared quantizer. Training-time and post-hoc quantization are different conditions and are reported as such.

**Capacity levels (v0.2.3).** M1 selects at least two capacity levels for each distractor-demand level:
- a **binding** level B_bind that is at least the decision requirement in the sense of a constructive witness (below) and below the requirement for predicting distractors as well, i.e. below R_pred = R_pred^{free} + D_dist (and below the sequential predictive lower bound where tractable);
- a **non-binding** level B_free at or above R_pred, and above the sequential predictive upper bound where tractable.
For H2 the same two numerical levels are used at both demand levels compared, so the interaction is evaluated at fixed capacity: B_bind must bind at the high demand level and B_free must be non-binding at both.
**Constructive witness:** for B_bind, M1 exhibits an explicit time-indexed deterministic machine within B_bind bits, for example the U_t equivalence construction or a smaller one found by search, and reports its exact decision value on the evaluation set. This shows that the budget permits good decisions in principle; without a witness the level is not used for H1–H2.

**Theoretical versus learned capacity.** All the quantities above describe time-indexed deterministic machines with exact or near-exact decisions on the enumerated support. A time-invariant recurrent network with a quantized state may need more states (for example to track time), may not find the witness by gradient training, and is affected by quantizer, optimisation and data. Whether a learned compact model can use a given budget is an empirical M2 question (§8: B10, B11) and is not implied by any M1 computation.

## 5. Exploration, leakage and candidate bank

**Exploration.** Observation-independent scripts (finite library for evaluation instances) or observation-only policies. Privileged simulator-state access in exploration is prohibited.

**Action-history leakage.** Actions from an observation-conditioned policy legitimately carry information about past observations, so chance-level action-only performance is not required. Instead, compute the expected baseline: the action-only Bayes posterior p(z | a₀…a_{T−1}) under the declared policy (equal to the prior for observation-independent scripts). A probe or model whose action-only performance exceeds that baseline beyond sampling error indicates unexplained leakage and blocks the run.

**Candidate bank** (provisional K = 64, H = 10): open-loop sequences over {left, right, forward, pickup, toggle} (drop and done excluded unless an outcome needs them). During development, banks from a seeded random generator may be compared with structured, goal-independent sequences (e.g. turn patterns combined with forward runs ending in pickup or toggle), using informativeness measures declared before the comparison and development data only. The final bank is fixed before confirmatory evaluation and must be independent of hidden state and of each instance's future objective. Report candidate informativeness: the fraction of (instance, objective) pairs with non-constant utility across the bank, the number of distinct outcome vectors produced by the bank, optimal-tie counts, and the gap between the bank optimum and the unconstrained optimum where tractable. Every candidate is replayed from a cloned query state including RNG and step counter (truncation at `max_steps` applies); clone replay is checked against deterministic reset-and-replay; the source environment's state hash must be unchanged after evaluation. Invalid actions are no-ops as in MiniGrid. Ties: lowest index; tie counts reported.

**Support (diagnostics, not proof).** No coverage measure here establishes that counterfactual predictions are supported; these are diagnostics for flagging likely extrapolation.
- *Preliminary proxy*: every length-3 action n-gram (provisional) of the candidate occurs at least n_min times (provisional threshold) in the exploration data.
- *State- or observation-conditioned coverage*: replay the candidate from the query state; for each step k, compute a local key (symbolic egocentric observation, or a declared abstraction such as front-cell type and state plus carried object) and check whether the pair (key, action) occurs at least n_min times (provisional threshold) in the exploration data. Report the fraction of covered steps per candidate.
- *Outcome-relevant transitions*: check whether each transition that changes an outcome feature (e.g. toggling a locked door while carrying the matching key) occurs in the exploration data.
Candidates failing any diagnostic are labelled and analysed separately, not discarded.

**Reporting.** Counts of generated, rejected, invalid, uninformative and out-of-support instances, with reasons. No handpicked cases.

**Positive control.** Stock `MiniGrid-MemoryS*` is a non-novel matched-pair memory task; use it to check that the oracles give EVM > 0 where expected. A non-memory control (all relevant factors visible at query time) must give EVM = 0.

## 6. Splits and data

Split by complete trajectories and configuration groups, never by frames. Development, confirmatory and held-out objective/feature splits with stable group IDs. Duplicate audit: `env.hash()` for exact states plus a layout-level audit. Held-out outcome features for T3 and held-out utility compositions for T2 are declared before the split. Objectives and outcome labels never enter pretraining.

## 7. Hypotheses (for M2/M3; not tested in M1)

The generic observation that predictive models can discard useful information is established prior art (see `research/literature_review.md`) and is not a contribution of this project.

Definitions: the **evaluation set** is instances that are history-identifiable for the decision, decision-dependent on history, bank-informative and in support; for H1–H3 it is further restricted to utilities over observation-measurable outcomes (§3), and instances using other outcomes are reported separately as a predictive-insufficiency diagnostic. **Regret** of a method on an (instance, objective) pair is r = max_a U_g(y(s_T, a)) − U_g(y(s_T, â)), where â is the method's choice. **Normalized regret** is r̃ = r / (max_a U_g(y(s_T, a)) − min_a U_g(y(s_T, a))), the regret divided by the bank's utility range under s_T; it lies in [0, 1], is defined on every evaluation instance because the evaluation set is bank-informative, and equals r for binary utilities. The primary metric is mean normalized regret over the evaluation set; raw regret is reported alongside. The **compact model** is the frozen quantized persistent state (budget B) from a predictive objective (B2/B3 family) with the shared readout.

**H1 (compact-state regret gap).** In the single primary cell (§9), mean normalized regret(compact) − mean normalized regret(learned full-history reference, same objective) ≥ Δ_min. The outcome is decided by the decision table in §9 and by nothing else. Failure to reject zero is not evidence of no gap.

**H2 (mechanism: information demand × binding capacity).** At fixed distractor quantity m, the gap increases with distractor predictive information demand D_dist (§2) when capacity binds, and this increase is larger than at non-binding capacity (§4).
- Primary H2 contrast (interaction): [gap(high D_dist, B_bind) − gap(low D_dist, B_bind)] − [gap(high D_dist, B_free) − gap(low D_dist, B_free)] ≥ Δ_min, decided with the §9 decision table.
- Secondary contrasts: the simple effect of D_dist at B_bind, and the simple effect of capacity at high D_dist. The capacity effect alone is partly expected from the information requirements and is not by itself evidence of the mechanism.
- The gap at B_free is **not assumed to vanish**: a learned model can have residual regret from optimisation, data, coverage or readout at any budget, and that residual is what the B10 comparison (§8) measures.
- Predictability at fixed D_dist is tested as an additional secondary contrast only if M1 shows the two can be varied independently; otherwise no claim is made about predictability as such.
- Relevant-fact decodability (best probe in the ladder at maximum probe data) is reported in the same cells. If the gap exists while relevant-fact decodability is at ceiling, the failure is classified as **encoded but not exploited** (readout or decision geometry), not as discarded information.
- Distractor and capacity factors are manipulated, so their effects are causal within the environment; the link between decodability and regret is correlational across models and is reported as such.

**H3 (resistance).** The H1 gap remains (H1 "supported" under the §9 decision table, applied to the gap of the control-modified compact model) under each control: (a) strongest readout in the ladder with maximum readout data; (b) balanced target or query weighting; (c) longer predictive horizons; (d) diverse action-conditioned auxiliary predictions; (e) memory-augmented forward–backward representation (or documented incompatibility); (f) counterfactual contrastive objective if compatible; (g) inverse-dynamics prediction from latent changes, shown by CALI to preserve control-state information under predictable distractors. If any control makes the gap equivalent to zero (§9), the failure is attributed to that factor and is not an unresolved failure; if any control's result is inconclusive, H3 is inconclusive. Controls get the tuning budget declared in §8.

**H4 (conditional, M4 only).** A new learning mechanism is designed only if H1–H3 leave a robust unresolved failure and an adversarial prior-art review does not find it explained.

## 8. Baselines and evaluation (M2; not implemented in M1)

| ID | Method | Pretraining signal | Outcome labels in pretraining |
|---|---|---|---|
| B0 | Current observation only | as B2 | No |
| B1 | Recurrent reconstruction (current-frame and history-reconstruction variants) | Observations | No |
| B2 | One-step latent prediction with explicit anti-collapse | Observations | No |
| B3 | Multi-step action-conditioned latent prediction | Observations | No |
| B4 | Diverse action-conditioned auxiliary predictions, including balanced weighting | Generic observation features declared before the split | No; overlap of auxiliary targets with outcome features reported |
| B5 | Learned full-history reference, same objective as the compared model | as compared model | No |
| B6 | Privileged candidate oracle (exact) | n/a | n/a |
| B7 | Random frozen encoder and recurrent state | None | No |
| B8 | Fact-oracle readout | n/a (true factors) | n/a |
| B9 | Memory-augmented forward–backward representation (Jeen et al. 2025), or evidence-based explanation of incompatibility | Reward-free forward–backward objective | No |
| B10 | High-capacity compact model: the same architecture and objective as the compact model, with budget at or above B_free (architecture-matched control) | as compact model | No |
| B11 | Budget-matched fact- or decision-supervised compact model at B_bind: **privileged-supervision diagnostic**, not an objective-free baseline | True relevant factors or outcome labels | **Yes** (diagnostic only) |

Shared small encoder + GRU; persistent state levels defined as quantized budgets (§4). Readout and probe capacity are reported separately. No hidden raw-history buffers or bypass. For each method report its supervision: pretraining targets, readout training data, outcome features seen by the readout, and auxiliary-target overlap.

B10's regret is **not assumed to be zero**: it separates loss from the budget from loss due to the architecture, objective, data or readout, and the B5–B10 difference separates the persistent-state architecture from the full-history one. B11 tests whether a learned model of this architecture can use B_bind for good decisions at all; it complements the M1 constructive witness (§4), which applies only to time-indexed machines.

**M2 requirements recorded in v0.2.3 (not implemented; required before M2 approval):**
1. Constructive evidence that each capacity level used for H1–H2 permits good decisions in principle (M1 witness, §4) and, empirically, B11 at B_bind.
2. B10 as an architecture-matched high-capacity control.
3. B11, labelled as a privileged-supervision diagnostic in every table and figure.
4. A precise definition of **balanced prediction weighting** (H3(b), B4): what is weighted (observation cells, prediction targets, horizons or auxiliary heads), how weights are computed, and any privileged information used to identify distractor cells or relevant targets. A variant that uses privileged distractor identity is reported as such and cannot support an objective-free claim.
5. Fair, explicitly reported tuning budgets: the same number of development-split configurations and the same search space size per method family, including H3 controls, with the search recorded.
6. Full-text review of LRC-JEPA (arXiv 2609.34375) and MEMAUDIT (arXiv 2605.02199) before M2 approval.
7. A defined method of aggregating across seeds (§9).
8. A declared readout interface (persistent state only, or persistent state plus o_T) consistent with the information-budget analysis: state-only pairs with R_term⁰, state plus o_T with R_term and with predictive classes refined by o_T (§4).

**Evaluation.**
- Regret, zero-regret rate and success per family and on the evaluation set; outcome-prediction quality (balanced accuracy, Brier) against a naive predictor.
- Linear and nonlinear fact probes with sample-efficiency curves (several probe-training sizes) and memorisation controls (control tasks with random labels of matched structure).
- T3: k-shot probe curves for held-out outcome features.
- Expected utility over posterior or stochastic draws, not utility of a point prediction, wherever outcomes are uncertain.

## 9. Statistics (provisional until locked)

- **Primary confirmatory comparison:** H1 only, in exactly **one primary cell**: one distractor quantity, one distractor-demand level, one capacity level, one compact method from the B2/B3 family and one readout interface, compared with B5 on mean normalized regret (§7). Only cells with D_dist > 0, a binding capacity level with a constructive witness (§4) and a non-empty observation-measurable evaluation set are eligible. The cell is selected by a rule recorded before selection, using development data only, and is locked by commit before the confirmatory split is accessed. H2 and H3 contrasts are secondary, with Holm correction within that declared family; anything else is exploratory and labelled so.

Five quantities are distinguished (v0.2.3). They may share a value but are named and justified separately:

| Quantity | Symbol | Provisional value | Role |
|---|---|---|---|
| Minimum scientifically meaningful effect | Δ_min | 0.05 normalized regret (5 percentage points of decisions for binary utilities) | Smallest gap the project would treat as scientifically meaningful; justification recorded separately from sample size |
| Statistical detection criterion | α | one-sided 95% lower confidence bound of the paired gap > 0 (α = 0.05) | Is there a positive gap at all? |
| Practical significance criterion | — | point estimate ≥ Δ_min | Is the estimated gap at least meaningful? |
| Equivalence margin | ε_eq | Δ_min | Two one-sided tests: the 90% interval within (−ε_eq, ε_eq) |
| Planning effect size | δ_plan | 2·Δ_min = 0.10 | Assumed true gap for power planning; a design assumption, not a prediction |

**Decision table** for H1, and for each secondary contrast tested "as H1". Rows are evaluated in this order; the first that applies decides, and every result falls in exactly one row:
1. **Equivalent** (90% interval within (−ε_eq, ε_eq)) → H1 **rejected**. This includes the case where the lower bound is above zero: a detectable gap smaller than ε_eq is reported as statistically detectable but practically negligible.
2. **Lower bound > 0, point estimate ≥ Δ_min, and the same sign in every seed** → H1 **supported**.
3. **Upper bound < 0** (one-sided 95%) and not equivalent → **reversed**: H1 is not supported, the reversed gap is reported, and the adequacy of the full-history reference (training, capacity, tuning) is audited before any interpretation.
4. **Otherwise inconclusive**, including a positive lower bound with point estimate below Δ_min, disagreement in sign between seeds, and intervals overlapping both zero and ±ε_eq.

**Power.** All parts of the decision rule are thresholds on the same estimate, so under a normal approximation the probability of "supported" at true gap δ with standard error SE is Φ((δ − max(1.645·SE, Δ_min)) / SE), ignoring the seed-sign condition. Consequences:
- At δ = Δ_min, the point-estimate requirement alone limits power to about **50%** whatever the sample size. E01 does not claim 80% power at Δ_min.
- At δ_plan = 0.10 and worst-case per-instance variance 1 (paired differences lie in [−1, 1]), 80% power for the full rule needs about **619** independent instances (detection needs 619; practical significance needs 284).
- The previous figure of about 2,500 instances (v0.2.2) gives 80% power for detection alone at δ = Δ_min, not for the full rule.
- Declaring equivalence when the true gap is zero needs about **3,426** independent instances for 80% power at ε_eq = 0.05 under worst-case variance. With fewer, a true null will often be reported as inconclusive rather than rejected.
- These figures ignore clustering by configuration group and the seed-sign requirement, both of which lower power. Final sample sizes and seeds are set after M2 development runs from the observed variance of paired differences, by simulating the complete decision rule including clustering and seed agreement, for 80% probability of "supported" at δ_plan. If the budget cannot reach that, the result is labelled exploratory.

**Uncertainty and seed aggregation** (provisional; locked with the thresholds). All training seeds are evaluated on the same configuration groups. The pooled estimate is the mean over seeds of the per-seed mean paired gap. Its interval comes from a bootstrap that resamples configuration groups, using the same resampled groups for every seed, and recomputes the pooled estimate. Seeds are treated as fixed, so the interval describes uncertainty over configurations for these trained models, not over training randomness. Per-seed estimates and intervals are reported individually. With 3–5 seeds, between-seed variance is not estimated reliably and no hierarchical interval is presented as such; the seed-sign condition in the decision table is the safeguard.

**Locking:** the primary cell, thresholds, sample sizes, evaluation set definition, seed aggregation and analysis code are fixed by commit hash before the confirmatory split is accessed.

## 10. M1 deliverables and gate (instrument validation only)

M1 is CPU-first. No neural training, no model, no novel loss, no paper claim.

Deliverables: version lock; environment and generator source with tests; configuration and seed manifest; dataset schema and trajectory visualisation; exact inference and oracle code; instance attribute report; information-requirement report; leakage audit; replay checks; resource log (platform, peak memory, wall time); exact commands.

Gate (each recorded as pass / fail / inconclusive in `results.md`):
1. **Replay:** clone replay equals reset replay on 100% of an audited sample; source state hash unchanged.
2. **Exact inference:** fast posterior equals brute-force enumeration on 100% of an audit set.
3. **Oracle consistency:** V(s_T) ≥ V(h_T) ≥ V(o_T) computed exactly; EVM > 0 on the MemoryEnv positive control; EVM = 0 on the non-memory control.
4. **Leakage:** excluded fields asserted absent; action-only Bayes baseline computed and equal to the analytical value for the declared exploration library.
5. **Attributes and counts:** all §3 attributes and §5 counts reported per family, including outcome measurability for every declared feature and the exact predictive-insufficiency loss V(h_T) − V(π) per utility family.
6. **Information competition** (revised in v0.2.3): generator computations show
   (a) at least two distractor-demand levels with D_dist > 0 differing between them, at which the terminal decision counts (R_term⁰, R_term) and the sequential-memory bounds (where tractable) are unchanged;
   (b) a non-empty observation-measurable utility family on which the evaluation set is non-empty at those levels;
   (c) for each demand level, a binding capacity level with a constructive witness and a non-binding level (§4);
   (d) whether predictability can be varied at fixed D_dist (and both at fixed m). If not, this is recorded and H2 claims are restricted to D_dist; this part alone does not fail the gate.
   If (a)–(c) cannot be met, the bounded fallback below applies.
7. **Sample adequacy:** report how many evaluation-set instances per family the generator can produce against the planning figures in §9 (about 619 for H1 at δ_plan, about 3,426 for an equivalence conclusion, both under worst-case variance and without clustering). Final sample sizes come from M2 development, not from these bounds.
8. **Round 6 diagnostic:** implemented from `research/experiments/E01/round6_diagnostic_spec.md` with regression tests reproducing every expected exact value there (§12).
9. **Resources** within budget (§13).

Passing M1 establishes a valid instrument. It is not evidence of representation failure or of a contribution.

**Bounded fallback if gate 6 fails** (v0.2.3):
1. Diagnose which assumption failed (for example: distractors cannot raise D_dist without changing decision counts; no witness fits below R_pred; the observation-measurable family is empty; enumeration is intractable at the needed sizes) and record it in `results.md`.
2. Consider at most **one** controlled simplification or alternative environment that targets the failed assumption, for example an observation overlay for distractors, fewer hidden factors, a shorter horizon, or a non-MiniGrid gridworld with the same oracle definitions, and re-run gates 1–7 on it.
3. If that also fails, or if the change would alter the research question, stop and seek owner review before expanding scope. No further environments are tried without an owner decision.

## 11. Changes from v0.1

v0.1 (commit `3e0b37d`) is preserved in git history. Its hypotheses, recorded here for continuity, were:
> H1: under matched capacity and data, conventional latent predictive training may lose information necessary for held-out decision objectives.
> H2: the gap may increase with partial observability and reduced state capacity.
> H3 (conditional): an alternative predictive objective may improve decision quality without extra task labels or storage.

They were replaced because "may" makes them unfalsifiable and their general form is established prior art. Other changes in v0.2: claim types T1–T4 replace "held-out objective families"; exact Bayes oracles and instance attributes replace visibility-based strata and the ≥20 / ≤5 point M1 thresholds; capacity is a quantized budget with evidence and distractor factors; action-history leakage is tested against a policy-specific baseline; the candidate bank, support and ties are specified; baselines B7–B9 added; one primary comparison with equivalence testing. Reasons and disposition: `research/reviews/2026-12-09_pr1_review_disposition.md`.

Changes in v0.2.1 (second adjudication, 2026-12-09): deterministic distractor sequences by default, with stochastic distractors only under an exact, validated inference rule (§2, §3); information requirements split into lossless storage, terminal decision classes, sequential memory and predictive classes, none described as a general bound on learned recurrent memory (§4); n-gram coverage demoted to a preliminary proxy with state-conditioned diagnostics (§5); development comparison of random and structured candidate banks with informativeness reporting (§5); worst-case paired-difference variance corrected from 0.25 to 1 (§9); Round 6 specification added (§12).

Changes in v0.2.2 (final technical verification, 2026-12-09): the exact posterior now requires each configuration's own script to produce the observed actions, not only that replaying them reproduces the observations, and the current-observation posterior is stated directly (§3); an evidence-age attribute is added (§3); terminal decision classes are given in two variants matching the readout design (§4); the sequential-memory "minimum" is replaced by lower and upper bounds, because the agreement relation on prefixes is not transitive and exact minimisation is NP-hard in general (§4); the relation R_term⁰ ≤ R_pred and its condition are stated (§4); inverse-dynamics prediction is added to the H3 controls (§7); implementation of M1 requires explicit owner authorisation (status).

Changes in v0.2.3 (after the final pre-approval review and its adjudication, 2026-12-10; disposition in `research/reviews/2026-12-10_final_review_disposition.md`):
- *Predictive and decision sufficiency* (§3, §4): the condition for predictive equivalence to imply decision equivalence is corrected. v0.2.2 allowed outcomes to be functions of "the history and the candidate's future observations", which does not imply the relation. Outcomes must be a common function of the candidate's future observations only, or a feature set must have an identical conditional joint distribution within each predictive class. Observation-measurable outcomes are used for H1–H3; others are a separately reported diagnostic, with an exact predictive-insufficiency loss V(h_T) − V(π).
- *Statistics* (§7, §9): the five quantities Δ_min, detection criterion, practical significance criterion, equivalence margin and planning effect are distinguished; power is computed for the complete acceptance rule (about 50% at Δ_min whatever n; about 619 instances at δ_plan = 0.10 under worst-case variance; about 3,426 for an equivalence conclusion); normalized regret is defined; exactly one primary cell is locked before confirmatory evaluation; an ordered, exhaustive decision table covers supported, rejected, reversed and inconclusive outcomes; seed aggregation is specified provisionally.
- *Distractor information demand* (§2, §7, §10): quantity, predictability, predictive information demand D_dist (excess predictive classes over a matched distractor-free support, horizon-dependent) and capacity are distinguished; H2 becomes an interaction between demand and binding capacity, without assuming that the gap vanishes at non-binding capacity; gate 6 is rewritten around D_dist and a constructive capacity witness; a bounded fallback replaces "stop before M2".
- *M2 requirements* (§4, §8): theoretical state-machine capacity is distinguished from learned capacity; B10 (high-capacity architecture-matched control) and B11 (budget-matched privileged-supervision diagnostic) are added; balanced weighting, tuning budgets, LRC-JEPA and MEMAUDIT full-text review, seed aggregation and the readout interface are recorded as requirements before M2 approval.

## 12. Earlier diagnostics

The Round 6 finite-state diagnostic is in M1 scope because it predicts that balanced target weighting (H3(b), B4) may close a frequency-induced gap. Its original code was not recovered. A reconstruction, specified in `research/experiments/E01/round6_diagnostic_spec.md`, was executed by the owner's second reviewer and its expected values were independently recomputed with exact rational arithmetic during this amendment; implementation and regression tests belong to M1. The finding is limited to the constructed finite-state problem, and uniform weighting is a mandatory simple baseline, not an original contribution. The Round 7 subset-selection diagnostic is supporting negative evidence only and is not an M1 requirement.

## 13. Resources

Provisional ceiling: ≤ 1M model parameters, ≤ 100k training transitions; pilot ceiling 4 GPU-hours or 12 CPU-hours. M1 is CPU-only; outcome labels come from symbolic simulator state without rendering where possible. Exact enumeration and per-candidate clone-and-replay costs are profiled, not assumed. GPU use in M2 requires the machine-specific checks recorded in the decision log entry of 2026-12-09 (driver state, PyTorch support for Pascal GPUs). No paid cloud or large pretrained models without owner decision; stop when the budget is exceeded and record partial findings.
