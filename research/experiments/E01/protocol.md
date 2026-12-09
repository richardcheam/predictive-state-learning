# E01 — Do compact predictive states preserve information needed for delayed decisions?

Version: **0.2.2 (draft, 2026-12-09)**. Supersedes v0.2.1 (commit `28b2ec0`), v0.2 (commit `47d1592`) and v0.1 (commit `3e0b37d`); see §11 for what changed and why.

Status: M1 (environment and instrument validation, CPU only, no neural training) requires explicit owner authorisation of implementation; acceptance of this document as a draft does not authorise it. M2 is not authorized. All numerical values marked *provisional* are design defaults, not agreed thresholds; they are revised with recorded reasons after development evidence and locked before any confirmatory data are accessed.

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

**Distractors.** m decision-irrelevant dynamic elements visible in the egocentric view, occupying dedicated cells that the agent cannot enter or interact with, that do not occlude other cells, and whose state affects no dynamics, outcome feature or utility. m is the **distractor load**.
- *Phase 1 (default): deterministic distractor sequences.* Each distractor follows a sequence drawn from a finite library Λ with a uniform prior over library entry and phase; the entry and phase are part of c and enumerated. **Distractor predictability** is defined as the mean conditional entropy of the next distractor observation given past observations, computed exactly from the generator, and is varied through the composition of Λ (e.g. short periodic vs. long aperiodic sequences) at fixed m.
- *Phase 2 (optional): stochastic distractors* (e.g. a Markov chain whose transition is replaced by a uniformly random colour with probability ε). Allowed only if the exact inference rule in §3 for stochastic distractors is implemented and matches explicit enumeration of noise realisations on small instances.
Whether predictability can be varied independently of m in MiniGrid is an M1 question.

**Observations.** Encoder input is the egocentric 7×7 view only: symbolic encoding for debugging, 56×56 RGB (8 px tiles) for validation. Excluded and asserted in tests: `mission`, absolute `direction`, full-grid renders, simulator coordinates, object IDs, `info` fields and any privileged metadata. Action history is allowed subject to §5. Mission-dependent reward and termination are disabled.

**Episode.** Exploration of fixed length T, then query: objective g ~ p(g), independent of c and of the history; then evaluation of the candidate bank from the query state s_T.

## 3. Information sets and oracles

Let h_T = (o₀, a₀, …, a_{T−1}, o_T) be the history and o_T the current observation. For an information set I, let p(c | I) be the exact posterior under the generator and exploration policy.

**Exact inference.** Assumptions: (i) a known finite prior p(c); (ii) deterministic agent dynamics and a deterministic observation function given c and, for Phase 2, the distractor noise realisation ξ; (iii) for evaluation instances, an observation-independent exploration script σ from a finite library, which is part of c (a script with internal randomness includes its seed in σ, so σ fixes the action sequence); (iv) distractors satisfy the separability conditions in §2; (v) the query time T is fixed and known. Let a_t(c) denote the action that the script in c takes at step t, and o_t(c) the observation produced by running that script in c. Under (i)–(v) with deterministic distractors,
p(c | h_T) ∝ p(c) · ∏_{t<T} 1[a_t(c) = a_t] · ∏_{t≤T} 1[o_t(c) = o_t].
Both factors are required: a configuration is consistent only if its own script produces the observed actions **and** running that script in it produces the observed observations. Replaying the observed actions in a configuration whose script would have acted differently is not a valid consistency test. Information conveyed by actions and their consequences (a blocked forward move, a successful toggle, a carried object drawn in view) is included automatically; visibility masks are recorded but are not the inference rule. With Phase 2 stochastic distractors, the observation factor becomes 1[non-distractor cells consistent] · P(distractor observations | c), and under (iv) the second term is computed exactly by a forward filter over the distractor chain instead of enumerating ξ; this must match explicit enumeration of ξ on small instances. Brute-force enumeration over the support of p(c) (and of ξ for Phase 2) is the reference; any faster procedure must match it exactly on an audit set. For an observation-only policy whose randomness is not part of c, the action factor is replaced by π(a_t | o_{0:t}); it is identical for all configurations consistent with the observations and cancels, but it must be the policy's own probability, not an indicator of replay success.

The current-observation posterior is p(c | o_T) ∝ p(c) · 1[o_T(c) = o_T]: each configuration, including its script, determines exactly one query-time observation, so no separate sum over histories is needed. This holds only when the exploration policy class is finite and part of c. **M1 evaluation instances therefore use a finite library of observation-independent exploration scripts σ** with known prior. Other exploration policies (e.g. random) may generate training data later, but are not used for exact-oracle evaluation instances unless their posterior is shown to be exact.

**Outcomes and utilities.** For candidate a and query state s, y(s, a) ∈ {0,1}^K is a vector of declared binary outcome features computed from the simulator over the candidate horizon (e.g. "door i open at end", "agent adjacent to object of colour j"). Utility U_g : {0,1}^K → [0, 1].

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

**Instance attributes** (recorded separately; not mutually exclusive strata):
- *History identifiability*: for each factor z_i, and for the decision-relevant outcome vector, whether p(· | h_T) is degenerate.
- *Current-observation identifiability*: the same under p(· | o_T).
- *Decision dependence on history*: whether a*_{h}(g) ≠ a*_{o}(g), and the conditional EVM given (o_T, g).
- *Candidate-bank informativeness*: whether max_a U_g − min_a U_g > 0 under s_T, and the number of optimal ties.
- *Candidate support* (§5).
- *Evidence age*: for each decision-relevant factor, the number of steps between the time it became history-identifiable and the query. This separates loss from limited capacity from loss through later updates overwriting earlier evidence.

Exact oracle checks validate the instrument. **They are not evidence of neural representation failure.**

## 4. Information requirements and capacity

Computed from the generator by enumeration on the finite support and reported for each factor level. These quantities describe the constructed task; none of them is a general lower bound on the memory of a learned recurrent network.
- **Lossless storage**: H(z), and H(z | o_T) with the current observation as side information. Entropy bounds the expected length of a variable-length lossless code; it is not a fixed-size memory requirement.
- **Terminal decision classes**: the number of distinct Bayes decision vectors (a*_{h}(g))_{g∈G}, with the declared tie rule, among query-time histories. Two variants are reported, matching the two possible readout designs (M2 must declare which it uses): R_term⁰ = log₂ of that number over all histories, when the readout sees only the persistent state; and R_term = log₂ max over o_T of that number among histories ending in o_T, when the readout also receives the current observation as side information. These count exactly what must be distinguishable at query time to preserve exact Bayes decisions with that tie rule on the enumerated support; tolerating near-optimal decisions or a different tie rule can need fewer classes.
- **Sequential memory (bounds, not an exact minimum)**: a recurrent state is updated step by step before the rest of the history is known. On the finite support, the histories reachable from different prefixes differ, so the relation "two prefixes agree on every continuation they share" is a compatibility relation, not an equivalence (it is not transitive), and finding the exact minimum number of states is the minimisation of an incompletely specified state machine, which is NP-hard in general. E01 therefore reports bounds for time-indexed deterministic machines:
  - *Lower bound* L_t: the size of a set of prefixes at step t that are pairwise incompatible (some shared continuation leads to different terminal decisions), found greedily (any such set gives a valid bound); at t = T, with the state read after o_T, it equals the R_term⁰ count. Any exactly decision-preserving deterministic machine needs at least max_t L_t states.
  - *Upper bound* U_t: the number of classes under the equivalence "identical sets of feasible continuations and identical terminal decisions on each"; a machine with U_t states at step t achieves exact decisions.
  R_seq is reported as the interval [log₂ max_t L_t, log₂ max_t U_t] and called exact only if the bounds coincide. The bounds apply to time-indexed machines; a time-invariant recurrent network may need more states than the upper bound (e.g. to track time), so the lower bound remains valid for it and the upper bound does not. None of these is a bound for approximate decisions, randomised codes or unquantized real-valued states. Whether the bounds are tractable and informative at useful sizes is an M1 question.
- **Predictive classes**: R_pred = log₂ of the number of query-time history classes with identical distributions of future observations under every candidate over horizon H (a valid equivalence, since it is defined by a function of the history). If every outcome feature is a function of the history and the candidate's future observations, histories in the same predictive class have the same outcome distributions and hence the same Bayes decisions, so R_term⁰ ≤ R_pred; M1 records for each outcome feature whether this condition holds. Distractors raise R_pred without raising the decision counts; this difference is the intended **information competition**. A sequential version of R_pred has the same bound issue as R_seq.

**Persistent state budget.** Floating-point dimensions are not a budget. The budget is B = Σ (dimensions × bits per dimension) over **all** state carried between steps (recurrent hidden state, frame stacks, any buffers), after a declared quantizer. Training-time and post-hoc quantization are different conditions and are reported as such. M1 chooses capacity levels so that B brackets the decision requirements (R_term, and R_seq where tractable) and those requirements plus distractor information.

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

Definitions: the **evaluation set** is instances that are history-identifiable for the decision, decision-dependent on history, bank-informative and in support. **Regret** of a method = mean over the evaluation set of max_a U_g − U_g(chosen a). The **compact model** is the frozen quantized persistent state (budget B) from a predictive objective (B2/B3 family) with the shared readout.

**H1 (compact-state regret gap).** At pre-declared levels of distractor load, predictability and capacity (fixed after M1), regret(compact) − regret(learned full-history reference, same objective) ≥ Δ_min.
- Supported: one-sided 95% lower bound of the paired gap > 0 and point estimate ≥ Δ_min.
- Rejected: 90% interval of the gap within (−Δ_min, Δ_min) (equivalence test).
- Otherwise inconclusive. Failure to reject zero is not evidence of no gap.

**H2 (mechanism).** At fixed distractor quantity, the gap increases with distractor predictability and decreases with capacity B; relevant-fact decodability (best probe in the ladder at maximum probe data) decreases in the same conditions.
- Pre-declared contrasts: gap(high predictability, low B) − gap(low predictability, low B) ≥ Δ_min, and gap(low B) − gap(high B) ≥ Δ_min, each tested as H1.
- Rejected if the contrasts are equivalent to zero.
- If the gap exists while relevant-fact decodability is at ceiling, the failure is classified as **encoded but not exploited** (readout or decision geometry), not as discarded information.
- Distractor and capacity factors are manipulated, so their effects are causal within the environment; the link between decodability and regret is correlational across models and is reported as such.

**H3 (resistance).** The H1 gap remains (lower bound > 0, point ≥ Δ_min) under each control: (a) strongest readout in the ladder with maximum readout data; (b) balanced target or query weighting; (c) longer predictive horizons; (d) diverse action-conditioned auxiliary predictions; (e) memory-augmented forward–backward representation (or documented incompatibility); (f) counterfactual contrastive objective if compatible; (g) inverse-dynamics prediction from latent changes, shown by CALI to preserve control-state information under predictable distractors. If any control makes the gap equivalent to zero, the failure is attributed to that factor and is not an unresolved failure.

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

Shared small encoder + GRU; persistent state levels defined as quantized budgets (§4). Readout and probe capacity are reported separately. No hidden raw-history buffers or bypass. For each method report its supervision: pretraining targets, readout training data, outcome features seen by the readout, and auxiliary-target overlap.

**Evaluation.**
- Regret, zero-regret rate and success per family and on the evaluation set; outcome-prediction quality (balanced accuracy, Brier) against a naive predictor.
- Linear and nonlinear fact probes with sample-efficiency curves (several probe-training sizes) and memorisation controls (control tasks with random labels of matched structure).
- T3: k-shot probe curves for held-out outcome features.
- Expected utility over posterior or stochastic draws, not utility of a point prediction, wherever outcomes are uncertain.

## 9. Statistics (provisional until locked)

- **Primary confirmatory comparison:** H1 only. H2 and H3 contrasts are secondary, with Holm correction within that declared family; anything else is exploratory and labelled so.
- **Minimum meaningful effect** Δ_min = 0.05 normalized regret on the evaluation set (*provisional*; 5 percentage points of decisions for binary utilities). Its scientific justification is recorded separately from sample size.
- **Sample size and power:** after M2 development runs, set the number of configurations and seeds from the **observed** variance of paired utility differences for 80% power at Δ_min, α = 0.05 one-sided. For M1 planning only, paired differences lie in [−1, 1], so the worst-case per-instance variance bound is 1; with independent instances this gives n ≈ (1.645 + 0.842)² / Δ_min² ≈ 2,500 at Δ_min = 0.05, an upper planning figure that clustering by configuration can raise and observed variance will normally lower. If the budget cannot reach the target power, the result is labelled exploratory.
- **Uncertainty:** paired bootstrap over configuration groups within each training seed, combined across seeds; per-seed estimates reported individually. With 3–5 seeds, between-seed variance is not estimated reliably and no hierarchical interval is presented as such; a confirmatory claim additionally requires the same sign in every seed.
- **Equivalence:** two one-sided tests at margin Δ_min (90% interval) for any claim that a gap closed.
- **Locking:** thresholds, sample sizes, evaluation set definition and analysis code are fixed by commit hash before the confirmatory split is accessed.

## 10. M1 deliverables and gate (instrument validation only)

M1 is CPU-first. No neural training, no model, no novel loss, no paper claim.

Deliverables: version lock; environment and generator source with tests; configuration and seed manifest; dataset schema and trajectory visualisation; exact inference and oracle code; instance attribute report; information-requirement report; leakage audit; replay checks; resource log (platform, peak memory, wall time); exact commands.

Gate (each recorded as pass / fail / inconclusive in `results.md`):
1. **Replay:** clone replay equals reset replay on 100% of an audited sample; source state hash unchanged.
2. **Exact inference:** fast posterior equals brute-force enumeration on 100% of an audit set.
3. **Oracle consistency:** V(s_T) ≥ V(h_T) ≥ V(o_T) computed exactly; EVM > 0 on the MemoryEnv positive control; EVM = 0 on the non-memory control.
4. **Leakage:** excluded fields asserted absent; action-only Bayes baseline computed and equal to the analytical value for the declared exploration library.
5. **Attributes and counts:** all §3 attributes and §5 counts reported per family.
6. **Information competition:** generator computations show factor levels where distractor load raises R_pred without raising the terminal decision counts (R_term⁰, R_term) or the sequential-memory bounds where tractable, where distractor predictability varies independently of quantity, and capacity levels that bracket the requirements. If such levels cannot be constructed, report it and stop before M2.
7. **Sample adequacy:** report how many evaluation-set instances per family the generator can produce against the worst-case planning figure (§9). Final sample sizes come from observed paired variance in M2 development, not from this bound.
8. **Round 6 diagnostic:** implemented from `research/experiments/E01/round6_diagnostic_spec.md` with regression tests reproducing every expected exact value there (§12).
9. **Resources** within budget (§13).

Passing M1 establishes a valid instrument. It is not evidence of representation failure or of a contribution.

## 11. Changes from v0.1

v0.1 (commit `3e0b37d`) is preserved in git history. Its hypotheses, recorded here for continuity, were:
> H1: under matched capacity and data, conventional latent predictive training may lose information necessary for held-out decision objectives.
> H2: the gap may increase with partial observability and reduced state capacity.
> H3 (conditional): an alternative predictive objective may improve decision quality without extra task labels or storage.

They were replaced because "may" makes them unfalsifiable and their general form is established prior art. Other changes in v0.2: claim types T1–T4 replace "held-out objective families"; exact Bayes oracles and instance attributes replace visibility-based strata and the ≥20 / ≤5 point M1 thresholds; capacity is a quantized budget with evidence and distractor factors; action-history leakage is tested against a policy-specific baseline; the candidate bank, support and ties are specified; baselines B7–B9 added; one primary comparison with equivalence testing. Reasons and disposition: `research/reviews/2026-12-09_pr1_review_disposition.md`.

Changes in v0.2.1 (second adjudication, 2026-12-09): deterministic distractor sequences by default, with stochastic distractors only under an exact, validated inference rule (§2, §3); information requirements split into lossless storage, terminal decision classes, sequential memory and predictive classes, none described as a general bound on learned recurrent memory (§4); n-gram coverage demoted to a preliminary proxy with state-conditioned diagnostics (§5); development comparison of random and structured candidate banks with informativeness reporting (§5); worst-case paired-difference variance corrected from 0.25 to 1 (§9); Round 6 specification added (§12).

Changes in v0.2.2 (final technical verification, 2026-12-09): the exact posterior now requires each configuration's own script to produce the observed actions, not only that replaying them reproduces the observations, and the current-observation posterior is stated directly (§3); an evidence-age attribute is added (§3); terminal decision classes are given in two variants matching the readout design (§4); the sequential-memory "minimum" is replaced by lower and upper bounds, because the agreement relation on prefixes is not transitive and exact minimisation is NP-hard in general (§4); the relation R_term⁰ ≤ R_pred and its condition are stated (§4); inverse-dynamics prediction is added to the H3 controls (§7); implementation of M1 requires explicit owner authorisation (status).

## 12. Earlier diagnostics

The Round 6 finite-state diagnostic is in M1 scope because it predicts that balanced target weighting (H3(b), B4) may close a frequency-induced gap. Its original code was not recovered. A reconstruction, specified in `research/experiments/E01/round6_diagnostic_spec.md`, was executed by the owner's second reviewer and its expected values were independently recomputed with exact rational arithmetic during this amendment; implementation and regression tests belong to M1. The finding is limited to the constructed finite-state problem, and uniform weighting is a mandatory simple baseline, not an original contribution. The Round 7 subset-selection diagnostic is supporting negative evidence only and is not an M1 requirement.

## 13. Resources

Provisional ceiling: ≤ 1M model parameters, ≤ 100k training transitions; pilot ceiling 4 GPU-hours or 12 CPU-hours. M1 is CPU-only; outcome labels come from symbolic simulator state without rendering where possible. Exact enumeration and per-candidate clone-and-replay costs are profiled, not assumed. GPU use in M2 requires the machine-specific checks recorded in the decision log entry of 2026-12-09 (driver state, PyTorch support for Pascal GPUs). No paid cloud or large pretrained models without owner decision; stop when the budget is exceeded and record partial findings.
