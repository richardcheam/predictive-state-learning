# Literature register

Initial reference register, not a systematic review. No paper here establishes our novelty, and failing to find an identical paper is not evidence of a research gap.

Check levels used below:
- **Bibliographic**: identifier, title, authors and date match a primary source.
- **Abstract**: the abstract was read; claims summarised from it only.
- **Full text**: the paper was read (five entries, 2026-12-09; see below).
- **Code inspection**: repository structure or specific source files examined, without running anything (one entry).
- **Code audit** / **Reproduced**: not done for any entry.

## Initial entries (round 8 record)

The first six entries were checked against bibliographic/abstract or project sources when preparing the original record. On 2026-12-09 all links were re-resolved and titles confirmed.

| Reference | Why it matters | Check level |
|---|---|---|
| [Littman, Sutton, Singh, Predictive Representations of State (NeurIPS 2001)](https://proceedings.neurips.cc/paper_files/paper/2001/hash/1e4d36177d71bbb3558e43af9577d70e-Abstract.html) | Action-conditioned multistep predictions as state; foundational overlap. | Abstract |
| [Lehnert, Littman, Frank, Reward-predictive representations generalize across tasks in reinforcement learning (PLOS CB 2020)](https://doi.org/10.1371/journal.pcbi.1008317) | Task transfer through reward-predictive abstraction. | Abstract |
| [Zheng et al., Learning State Representations from Random Deep Action-conditional Predictions (NeurIPS 2021, arXiv 2102.04897)](https://proceedings.nips.cc/paper_files/paper/2021/hash/c71df24045cfddab4a963d3ac9bdc9a3-Abstract.html) | Random general value functions as auxiliary tasks; strong baseline (E01 B4). | Abstract |
| [Maes et al., LeWorldModel (arXiv 2603.19312)](https://arxiv.org/abs/2603.19312) | End-to-end latent prediction with anti-collapse regularization; lightweight baseline inspiration. | Abstract/project |
| [Zhou & Zhang, Learning Counterfactual World Models for Embodied Reasoning under Partial Observability, CLWM (arXiv 2609.05834)](https://arxiv.org/abs/2609.05834) | Recurrent belief state and counterfactual contrastive objective; its separability metric uses intervention-outcome labels, close to E01's regret. Full-text comparison below. | Full text (v2) |
| [Liu et al., Toward Physically Grounded JEPA World Models for Goal-Conditioned Robotic Planning (arXiv 2609.03565)](https://arxiv.org/abs/2609.03565) | Inverse dynamics and state alignment; additional supervision changes comparison. | Abstract |

Environment documentation: [MiniGrid](https://minigrid.farama.org/) and [repository](https://github.com/Farama-Foundation/Minigrid). Source of minigrid 3.3.0 read on 2026-12-09 (`minigrid_env.py`, `wrappers.py`, `envs/memory.py`, `core/grid.py`): `see_through_walls` defaults to False; `step()` returns an empty `info`; the dict observation includes `mission` and absolute `direction`; stock `MemoryEnv` is a matched-pair memory task.

## Added 2026-12-09 (independent review)

### Mandatory full-text comparisons (completed 2026-12-09)

| Reference | Version read | Check level | Code |
|---|---|---|---|
| [Li & Song, Invariance Is Not Enough, CALI (arXiv 2612.07779)](https://arxiv.org/abs/2612.07779) | v1, 10 pp. | Full text | None linked in the paper |
| [Zhou & Zhang, Counterfactual World Models, CLWM (arXiv 2609.05834)](https://arxiv.org/abs/2609.05834) | v2, 11 pp. (NeurIPS 2026 workshop) | Full text | None linked; custom simulators not released in the paper |
| [Zhou et al., LATER (arXiv 2611.25671)](https://arxiv.org/abs/2611.25671) | v1, 9 pp. | Full text | None linked |
| [Jeen, Bewley, Cullen, Zero-Shot RL Under Partial Observability (RLC 2025 / RLJ, arXiv 2506.15446)](https://arxiv.org/abs/2506.15446) | v1, 23 pp. | Full text (main paper; appendix skimmed for compute) | [github.com/enjeeneer/bfms-with-memory](https://github.com/enjeeneer/bfms-with-memory) (MIT); structure and `agents/fb_m/{models,agent}.py` inspected, not run |
| [Ni et al., Bridging State and History Representations (ICLR 2024, arXiv 2401.08898)](https://arxiv.org/abs/2401.08898) | v3, 45 pp. | Full text of main paper (pp. 1–10); appendix proofs not checked | [github.com/twni2016/self-predictive-rl](https://github.com/twni2016/self-predictive-rl), not inspected |

#### CALI (arXiv 2612.07779)
- **Method.** LeWM-style JEPA (latent prediction + SIGReg) on single 64×64 or 224×224 frames of PushT and Two-Room (fully observed apart from distractors). Adds cross-view predictive equivalence over two renderings with independent background sprites, and an inverse-dynamics head that predicts the action from the latent change z_{t+1} − z_t (training only). CEM planning against a goal image.
- **Established.** In a controlled PushT testbed with predictable periodic distractors, increasing distractor *count* (0–8) drives the control-state linear-probe R² from 0.65 to 0.04 (concat inverse dynamics) while distractor state becomes decodable; latent-change inverse dynamics keeps R² ≈ 0.65 at four distractors. Decodability does not imply planning: a frozen DINOv2 encoder (R² 0.63) and a concat-ID model trained on 10k episodes (R² 0.65) reach 0% and 8% success; clean LeWM keeps control-state R² 0.84 under held-out distractors yet succeeds in 16.9% of cases. A fixed bank of 257 candidate plans per start state (300 states, 77,100 simulator executions) shows ranking fidelity correlating with closed-loop success (ρ = 0.91 over 52 evaluations; described by the authors as descriptive correlations over overlapping models).
- **Overlap with E01.** Capacity displacement by predictable distractors (H2's direction); decodable-but-misranked states (E01's failure categories 2 vs 3); simulator-grounded candidate-bank evaluation (E01's regret).
- **Could invalidate.** Any E01 contribution claiming that predictable distractors displace decision-relevant information, that linear decodability does not imply decision quality, or that candidate-bank ranking against simulator outcomes is a new evaluation.
- **Unresolved.** No memory, delay or partial observability beyond distractors; objective (goal image) known at planning time; distractor predictability not varied independently of quantity; no quantized state budget; number of training runs per cell not stated; concat-ID comparison described as preliminary.
- **Implications.** Latent-change inverse dynamics is a known remedy and is now an H3 control (protocol §7(g)). E01's distinct question must be retention of delayed evidence under partial observability with the objective withheld, with predictability varied independently of quantity and a quantized budget.

#### CLWM (arXiv 2609.05834)
- **Method.** RSSM-style recurrent belief (200-dim deterministic, 32-dim stochastic) with reconstruction or representation prediction, reward and value heads, and a supervised contrastive loss over M = 64 open-loop intervention rollouts per anchor; positives and negatives defined by **privileged intervention-outcome labels**, with same-belief, perceptual-alias (LPIPS) and value-disagreement negatives; optional outcome-prediction head. MPC planning on predicted reward plus value.
- **Established.** On three custom partially observed tasks (Occluded Push, Aliased Maze, Deferred Kitchen; 5 seeds, 100 test episodes), success rises over the strongest non-counterfactual baseline by 9.5 points (Occluded Push) and 11.6 points (Aliased Maze), and Deferred Kitchen return from 62.8 to 72.3; counterfactual separability (AUROC of latent distance against outcome disagreement) correlates with success across five baseline model classes (r = 0.94 and 0.95), which is a small number of points per task.
- **Overlap with E01.** Formalises "counterfactual collapse": histories or candidate interventions close in latent space despite different outcomes, under partial observability and compression. Its separability audit, using intervention-outcome labels on fixed candidate rollouts, is close to E01's outcome-based regret.
- **Could invalidate.** Any claim that evaluating predictive states by action-conditioned outcome distinctions under partial observability, or the conceptual point that prediction-induced and control-induced equivalences differ under compression, is new.
- **Unresolved.** Training uses privileged outcome labels and reward, so it does not address objective-withheld pretraining; the authors note the absence of supervision-matched controls (outcome head without contrastive loss; baselines given the same labels); no capacity or distractor-predictability manipulation; no exact oracle separating unavailable from discarded information; correlation evidence rests on five baselines; simulators and code not released in the paper.
- **Implications.** CLWM-style contrastive training is a label-using method; if included (H3(f)) it must be compared with baselines given the same labels, and reported as using outcome supervision.

#### LATER (arXiv 2611.25671)
- **Method.** Reconstructed CF-JEPA backbone (controllable and action-adversarial latent streams; inverse dynamics, gradient reversal, SIGReg) plus two GRU memory writers over completed real transitions (2 tokens per bank; 384 FP32 persistent scalars), an action-conditioned response bridge (gated rank-8 correction), and multi-cut auxiliary prediction. Memory banks are frozen during candidate rollouts. Goal-conditioned CEM.
- **Established.** On synthesised two-stage tasks where an early probe reveals a physical property (friction, passage rule) before a reset and a later query: terminal success on distracted Two-Stage PushT 15.5% → 25.0% (paired 95% CI for the gain [3.0, 16.0]); ridge-readout physical prediction MAE 23.70 → 17.08 mm. Controlled history interventions with query observation and action fixed: an opposite-friction history raises MAE to 34.15 mm, removing the probe to 26.37 mm, changing only historical distractors leaves 16.76 mm. Holding the memory bank at its earlier state *improves* later prediction (23.94 → 17.16 mm at 2.0 s), i.e. later updates overwrite useful evidence. A matched Joint-GRU control (384 FP32 scalars) gives 14.0% vs. 17.0% (single continuation run).
- **Overlap with E01.** Delayed physical evidence and within-episode memory; matched-history interventions with fixed query; retention vs. readout (E01's discarded vs. unexploited); separate fit/development/confirmation splits.
- **Could invalidate.** Claims that matched-history interventions, the retention–readout distinction, or memory overwriting by later updates are new.
- **Unresolved.** Effects are modest with 2–3 training seeds and some interim estimates; no exact oracle of what was identifiable; objective known at planning time; budget stated in FP32 scalars, not quantized bits; no distractor-predictability or capacity sweep; code not released in the paper.
- **Implications.** E01 records evidence age (protocol §3) to separate overwriting from capacity limits. A frozen-memory baseline is a possible later comparison, not an E01 requirement.

#### Jeen et al. 2025 (arXiv 2506.15446)
- **Method.** Forward–backward (FB) behaviour foundation model with GRU memory models for the forward model, backward model and policy (FB-M); reward-free pretraining on RND-collected ExORL datasets (Walker, Cheetah, Quadruped); at test time the task embedding is inferred from up to 10,000 reward-labelled trajectories, with reward a function of the final Markov state.
- **Established.** Memory-free FB and HILP degrade under noisy (σ = 0.2) and flickering (p = 0.2) states and under unobserved mass/damping changes; FB-M recovers much of the gap (5 seeds, IQM, 95% bootstrap intervals). Two failure modes are named: state misidentification (forward model) and task misidentification (backward model). GRUs outperform transformer and S4d memory at a fixed 1024-dim hidden state; non-GRU memory in both F and B collapses training.
- **Overlap with E01.** Reward-free pretraining followed by generalisation to tasks unseen during pretraining under partial observability, with tasks specified through limited labelled data (E01's T3 analogue).
- **Could invalidate.** Any claim that memory is needed, or helps, for objective-agnostic pretraining under partial observability in general.
- **Unresolved.** Partial observability is short-range (noise, flicker, dynamics context) on high-coverage data; no delayed evidence, capacity budget, distractor competition, or diagnosis of which information was lost; evaluation is closed-loop return, not decisions over a fixed candidate bank. Compute: about 20 A100 GPU-hours per FB-M run per domain and about 65 GPU-days for the core experiments.
- **Code inspection.** The FB-M models and agent take a `discrete_actions` flag (no actor; action selection from the forward model), so a discrete-action MiniGrid adaptation is plausible without new algorithmic work. Not run.
- **Implications for B9.** FB-M produces values for its own policy, not for open-loop candidate sequences. E01 can (a) use FB-M's frozen forward memory state as a representation probed by the shared readout, and/or (b) report FB-M's closed-loop zero-shot return as a separate evaluation. Which applies is an M2 design decision; feasibility on local hardware requires profiling at MiniGrid scale.

#### Ni et al. 2024 (arXiv 2401.08898)
- **Method.** Theory of state and history abstractions: Q*-irrelevance, self-predictive (model-irrelevance: reward prediction RP plus next-latent prediction ZP) and observation-predictive (belief: RP, recurrent update and next-observation prediction OP). Minimalist algorithm: model-free RL with a single ZP auxiliary loss using stop-gradient targets.
- **Established.** OP + recurrent encoder implies ZP; ZP + RP implies Q*-irrelevance; ZP alone is trivially satisfied by a constant representation. ℓ2 ZP objectives are unbiased in deterministic environments (Props. 1–2). Stop-gradient targets avoid collapse in linear models (Thm. 3). Empirically: with i.i.d. Gaussian (unpredictable) distractor dimensions, OP degrades faster than ZP; on 20 MiniGrid tasks (9 seeds), end-to-end OP > ZP > R2D2.
- **Overlap with E01.** Supplies the theory linking predictive objectives to decision sufficiency in POMDPs, and evidence that the choice of predictive target interacts with distractors.
- **Could invalidate.** Claims that the relations between predictive, self-predictive and value-sufficient history representations are new.
- **Unresolved.** Encoders are always trained with a reward-driven RL loss, so objective-withheld pretraining is not studied; distractors are unpredictable noise, not predictable dynamics; no capacity budget.
- **Implications.** Objective-free ZP baselines (E01 B2) need explicit anti-collapse; observation-predictive baselines (B1, B3) are likely strongest in deterministic MiniGrid. In E01, an exact observation-predictive state is decision-sufficient whenever outcomes are functions of future observations, so a decision gap must come from approximation (capacity, data, coverage, weighting, or latent targets); protocol §4 states this relation.

#### Combined assessment
None of the five papers reports the combination E01 targets: objective-withheld predictive pretraining, delayed evidence under partial observability, exact oracles separating unavailable from discarded from unexploited information, a quantized state budget, and distractor predictability varied independently of quantity. Each component has close precedent. This is not evidence of novelty; it identifies where E01 could add evidence if its hypotheses hold, and where the generic versions of its claims are already established.

### Mandatory full-text comparisons before M2 approval (completed 2026-12-10)

Read level matters and is stated: the PDF endpoints returned unreadable binary, so both were read from the arXiv HTML rendering. Main text verbatim; some appendices were available only as a model-extracted summary and are marked. Nothing here is a claim of novelty for E01.

#### LRC-JEPA (arXiv 2609.34375v1, Huang, Chu, Liang, Zhao; 28 Sep 2026)
- **Read level.** Verbatim: Sections 1-6, Theorem 2 statement, Appendix A. Summary only (not verbatim): Appendix B.1 onward (assumptions, proof details, Tables 4-8, Figs 7-8).
- **Method.** A method paper. A compact predictive state z (the only quantity rolled forward and planned over) is separated from a training-only residual-context embedding u used by a reconstruction decoder; loss = prediction + SIGReg on z + a temporal VICReg-style regulariser on u + reconstruction. Planning is CEM on z toward an image-goal.
- **"Competition".** Informal: described as a capacity-allocation problem; no formal definition. Capacity is swept only through latent width, number of context queries and PCA rank. The distractor is an action-independent, trajectory-persistent static pattern blended into frames at varying opacity; its predictability and information demand are not measured.
- **Evaluation.** Fully observed 224x224 frames with 3-frame context; simulated image-goal planning (Cube, Push-T, TwoRoom), offline action recovery on Bridge-v2; probes use simulator quantities or pseudo-labels. No exact oracle, no partial observability or delayed evidence, no objective-withheld comparison across objectives, no history/observation/privileged comparison.
- **Caveats on its claims.** The headline "120x" and "38%" figures could not be traced to a table in the text read; theory assumes Gaussian linear-controlled dynamics and a global minimiser.
- **Overlap with E01.** Closest neighbour on the motivation: a compact predictive latent loses control-relevant content to a persistent, predictable nuisance, and capacity is swept. **Differences:** E01 asks an evaluation question with exact finite-support oracles, delayed evidence, a quantised bit budget, and distractor demand separated from predictability; LRC-JEPA proposes an architectural bypass (u) and tests planning success.
- **Implications for E01.** (i) The bypass is a candidate *control* (a compact state plus a training-only context path); implementing it is a new method component and needs separate owner approval. (ii) The report must not describe persistent-distractor interference as new. (iii) Its PCA-rank logistic-curve analysis is a usable template for capacity-response curves.

#### MemAudit (arXiv 2605.02199v1, Bhargava & Barrento; 4 May 2026)
- **Read level.** Verbatim: abstract, Sections 1-7 and the start of Section 8, Tables 1-4. Summary only (not verbatim): rest of Section 8 and Appendices A-E.
- **Method.** An evaluation protocol for budgeted long-term LLM memory writing: a finite package (candidate memory items, costs, evidence units, coverage matrix, budget) with a monotone submodular coverage utility, an exact package oracle (branch-and-bound certified by an independent MILP; 1,200 of 1,200 matches), union denominators for external memory stores, and an analysis-only bound that separates extraction from selection.
- **Differences from E01.** The oracle is a hindsight optimum over the realised package (query requirements known to it), not a Bayes oracle over a latent state; no learned representations, distractors, history/current-observation/privileged-state comparison, or decision value. Capacity is one scalar knapsack. No balanced weighting, tuning-budget or held-out-tuning protocol is described.
- **Reusable practice for E01.** Certify oracles two independent ways and report the match rate (M1 does this for posteriors and values); report ratio-to-oracle with bootstrap intervals over seeds; separate extraction from selection (analogous to B10/B11); run a cost-model sensitivity check (here: quantiser design and bit accounting); keep candidate generation blind to queries and audit labelling.

#### Cumulative assessment after all seven mandatory comparisons
No paper read reports the combination E01 targets: objective-withheld predictive pretraining, delayed evidence under partial observability, exact Bayes oracles separating unavailable, discarded and unexploited information, a quantised state budget with constructive witnesses, and distractor predictive demand varied separately from predictability. Each component has close precedent (LRC-JEPA for persistent-predictable-nuisance competition; MemAudit for exact budgeted-memory oracles; CALI, LATER, Ni et al. and the others in the earlier entries). This is an assessment of non-overlap in the papers read, not evidence of novelty; the review must be revisited if new work appears.

### Foundations and adjacent work

| Reference | Relevance | Check level |
|---|---|---|
| [Subramanian et al., Approximate information state for approximate planning and RL in partially observed systems (JMLR, arXiv 2010.08843)](https://arxiv.org/abs/2010.08843) | Sufficient history summaries with bounded loss; reward-dependent. | Abstract |
| Pfleeger, State Reduction in Incompletely Specified Finite-State Machines (IEEE Trans. Computers C-22(12):1099–1102, 1973) | Exact minimisation of incompletely specified machines is NP-complete; basis for reporting sequential-memory bounds in E01 §4. | Bibliographic, via later citing works (paper not read) |
| [Poupart & Boutilier, Value-Directed Compression of POMDPs (NIPS 2002)](https://proceedings.neurips.cc/paper/2002/hash/14ea0d5b0cf49525d1866cb1e95ada5d-Abstract.html) | Compression that preserves policy evaluation preserves decision quality. | Bibliographic (search result) |
| [Grimm et al., The Value Equivalence Principle for Model-Based RL (arXiv 2011.03506)](https://arxiv.org/abs/2011.03506) | Models equivalent with respect to given policies and functions; what to preserve for a set of objectives. | Bibliographic |
| [Barreto et al., Successor Features for Transfer in RL (arXiv 1606.05312)](https://arxiv.org/abs/1606.05312) | Transfer to rewards linear in known features; why E01's T2 can be a solved case. | Bibliographic |
| [Lehnert & Littman, Successor Features Combine Elements of Model-Free and Model-based RL (arXiv 1901.11437)](https://arxiv.org/abs/1901.11437) | Links successor features and reward-predictive abstractions. | Bibliographic |
| [Touati & Ollivier, Learning One Representation to Optimize All Rewards (arXiv 2103.07945)](https://arxiv.org/abs/2103.07945); [Touati, Rapin, Ollivier, Does Zero-Shot RL Exist? (arXiv 2209.14935)](https://arxiv.org/abs/2209.14935) | Forward–backward representations for zero-shot RL. | Bibliographic |
| [Sutton et al., Horde (AAMAS 2011)](https://www.cs.huji.ac.il/~jeff/aamas11/papers/A6_R70.pdf) | General value functions as predictive knowledge. | Bibliographic (search result) |
| [Veeriah et al., Discovery of Useful Questions as Auxiliary Tasks (arXiv 1909.04607)](https://arxiv.org/abs/1909.04607) | Learned auxiliary predictions. | Bibliographic |
| [Guo et al., Bootstrap Latent-Predictive Representations for Multitask RL (arXiv 2004.14646)](https://arxiv.org/abs/2004.14646) | Latent prediction in partially observed multitask settings. | Bibliographic |
| [Gregor et al., Shaping Belief States with Generative Environment Models for RL (arXiv 1906.09237)](https://arxiv.org/abs/1906.09237) | Probing belief states; multi-step prediction needed for stable beliefs. | Abstract |
| [Pasukonis, Lillicrap, Hafner, Evaluating Long-Term Memory in 3D Mazes (arXiv 2210.13383)](https://arxiv.org/abs/2210.13383) | Offline probing of memory; candidate external validation. | Abstract |
| [Hewitt & Liang, Designing and Interpreting Probes with Control Tasks (arXiv 1909.03368)](https://arxiv.org/abs/1909.03368) | Memorisation controls for probes. | Bibliographic |
| [Xu et al., A Theory of Usable Information Under Computational Constraints (arXiv 2002.10689)](https://arxiv.org/abs/2002.10689) | Decodability is relative to a predictor family. | Abstract |
| [Tomar, Mishra, Zhang, Learning Representations for Pixel-based Control: What Matters and Why? (arXiv 2111.07775)](https://arxiv.org/abs/2111.07775) | Representation objectives under distractors. | Bibliographic |
| [Lambert et al., Objective Mismatch in Model-based RL (arXiv 2002.04523)](https://arxiv.org/abs/2002.04523) | Prediction accuracy vs control performance. | Bibliographic |
| [Sobal et al., Learning from Reward-Free Offline Data: A Case for Planning with Latent Dynamics Models (arXiv 2502.14819)](https://arxiv.org/abs/2502.14819) | Reward-free JEPA latent dynamics vs RL on unseen tasks and layouts. | Abstract |
| [Ni, Eysenbach, Salakhutdinov, Recurrent Model-Free RL Can Be a Strong Baseline for Many POMDPs (arXiv 2110.05038)](https://arxiv.org/abs/2110.05038); [Ni et al., When Do Transformers Shine in RL? (arXiv 2307.03864)](https://arxiv.org/abs/2307.03864) | Memory baselines; separating memory from credit assignment. | Bibliographic |
| [Gelada et al., DeepMDP (arXiv 1906.02736)](https://arxiv.org/abs/1906.02736); [Zhang et al., Learning Invariant Representations for RL without Reconstruction (arXiv 2006.10742)](https://arxiv.org/abs/2006.10742); [Allen et al., Learning Markov State Abstractions (arXiv 2106.04379)](https://arxiv.org/abs/2106.04379); [Lamb et al., Multi-Step Inverse Models (arXiv 2207.08229)](https://arxiv.org/abs/2207.08229); [Bellemare et al., A Geometric Perspective on Optimal Representations (arXiv 1901.11530)](https://arxiv.org/abs/1901.11530) | State abstraction and representation theory. | Bibliographic |
| [Morad et al., POPGym (arXiv 2303.01859)](https://arxiv.org/abs/2303.01859); [Pleines et al., Memory Gym (arXiv 2309.17207)](https://arxiv.org/abs/2309.17207) | Alternative memory benchmarks; semantics not yet compared. | Bibliographic |
| [Lehnert, Frank, Littman, Reward-Predictive Clustering (arXiv 2211.03281)](https://arxiv.org/abs/2211.03281) | Deep reward-predictive abstractions and transfer. | Abstract |
| [Bhargava & Barrento, MEMAUDIT (arXiv 2605.02199)](https://arxiv.org/abs/2605.02199) | Exact oracle evaluation of budgeted memory writing before queries are known (LLM memory); relevant to round 7. | Full text (HTML; appendices summarised), 2026-12-10 |
| [Penzkofer et al., CORA (arXiv 2611.40967)](https://arxiv.org/abs/2611.40967) | Fixed recurrent memory on MiniGrid MemoryS11 with probing. | Abstract |

## Prior discussion leads

Carried forward from discussions. On 2026-12-09 every arXiv identifier below was resolved through the arXiv API and its title matched the name given; abstracts were read for those marked *(abstract)*. This is not an assessment of their claims.
- AD-E2E-JEPA: https://arxiv.org/abs/2609.34085 (user-supplied); LRC-JEPA: https://arxiv.org/abs/2609.34375 *(full text via HTML, above)*; H-JEPA: https://arxiv.org/abs/2610.06805 *(abstract)*; PAST-WM: https://arxiv.org/abs/2612.06840 *(abstract; persistent action-consequence states, close to the project framing)*.
- D-JEPA: https://arxiv.org/abs/2609.24749 *(abstract; "decision-local prediction gap")*; CALI: https://arxiv.org/abs/2612.07779 (full text, above); controlled world-model identifiability: https://arxiv.org/abs/2607.22430.
- LATER: https://arxiv.org/abs/2611.25671 (full text, above); LeMémoire: https://arxiv.org/abs/2611.38780 *(abstract)*; Later-Use Memory: https://arxiv.org/abs/2612.11121 *(abstract; deciding what to keep before the question arrives, streaming video)*.
- Olaf-World: https://arxiv.org/abs/2602.10104; cross-world action transfer: https://arxiv.org/abs/2612.06101.
- [MIRAGE](https://kyutai.org/mirage), [JoyAI-VL-Interaction](https://github.com/jd-opensource/JoyAI-VL-Interaction), Thinking Machines interaction models (**no source identified**), [VL-JEPA](https://arxiv.org/abs/2512.10942).
- Still to search: rate-distortion, reward-free exploration, bisimulation, information complementarity, active perception, finite-memory control, compositional dynamics and cross-embodiment transfer.

## Review process

For each close competitor record exact citation/version, training objective, observability, supervision, capacity, data, intervention support, held-out split, metrics, available code, limitations, and whether it invalidates a proposed contribution. Follow citations backward and forward. Search adjacent fields and negative evidence. Extend this register when a specific experiment or hypothesis requires it; do not claim exhaustive coverage.
