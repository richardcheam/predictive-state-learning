# Literature register

Initial reference register, not a systematic review. No paper here establishes our novelty, and failing to find an identical paper is not evidence of a research gap.

Check levels used below:
- **Bibliographic**: identifier, title, authors and date match a primary source.
- **Abstract**: the abstract was read; claims summarised from it only.
- **Full text**: the paper was read. *No entry has reached this level yet.*
- **Code audit** / **Reproduced**: not done for any entry.

## Initial entries (round 8 record)

The first six entries were checked against bibliographic/abstract or project sources when preparing the original record. On 2026-12-09 all links were re-resolved and titles confirmed.

| Reference | Why it matters | Check level |
|---|---|---|
| [Littman, Sutton, Singh, Predictive Representations of State (NeurIPS 2001)](https://proceedings.neurips.cc/paper_files/paper/2001/hash/1e4d36177d71bbb3558e43af9577d70e-Abstract.html) | Action-conditioned multistep predictions as state; foundational overlap. | Abstract |
| [Lehnert, Littman, Frank, Reward-predictive representations generalize across tasks in reinforcement learning (PLOS CB 2020)](https://doi.org/10.1371/journal.pcbi.1008317) | Task transfer through reward-predictive abstraction. | Abstract |
| [Zheng et al., Learning State Representations from Random Deep Action-conditional Predictions (NeurIPS 2021, arXiv 2102.04897)](https://proceedings.nips.cc/paper_files/paper/2021/hash/c71df24045cfddab4a963d3ac9bdc9a3-Abstract.html) | Random general value functions as auxiliary tasks; strong baseline (E01 B4). | Abstract |
| [Maes et al., LeWorldModel (arXiv 2603.19312)](https://arxiv.org/abs/2603.19312) | End-to-end latent prediction with anti-collapse regularization; lightweight baseline inspiration. | Abstract/project |
| [Zhou & Zhang, Learning Counterfactual World Models for Embodied Reasoning under Partial Observability, CLWM (arXiv 2609.05834)](https://arxiv.org/abs/2609.05834) | Recurrent belief state and counterfactual contrastive objective; its separability metric uses intervention-outcome labels, close to E01's regret. **Mandatory full-text comparison before M2.** | Abstract |
| [Liu et al., Toward Physically Grounded JEPA World Models for Goal-Conditioned Robotic Planning (arXiv 2609.03565)](https://arxiv.org/abs/2609.03565) | Inverse dynamics and state alignment; additional supervision changes comparison. | Abstract |

Environment documentation: [MiniGrid](https://minigrid.farama.org/) and [repository](https://github.com/Farama-Foundation/Minigrid). Source of minigrid 3.3.0 read on 2026-12-09 (`minigrid_env.py`, `wrappers.py`, `envs/memory.py`, `core/grid.py`): `see_through_walls` defaults to False; `step()` returns an empty `info`; the dict observation includes `mission` and absolute `direction`; stock `MemoryEnv` is a matched-pair memory task.

## Added 2026-12-09 (independent review)

### Mandatory full-text comparisons before M2 approval

| Reference | Claimed contribution (from abstract) | Relation to E01 | Check level |
|---|---|---|---|
| [Li & Song, Invariance Is Not Enough: Action-Grounding for Distractor-Robust Planning with JEPA World Models, CALI (arXiv 2612.07779, Dec 2026)](https://arxiv.org/abs/2612.07779) | Predictable distractors can displace control-state information from JEPA latents; plan costs can be poor even when the state is linearly decodable; simulator-grounded plan-ranking test. | Overlaps E01 H1/H2 and the discarded vs. encoded-but-unexploited distinction. | Abstract |
| [Zhou et al., LATER: Learning Action-Conditioned Temporal Evidence Retrieval for Predictive World Models (arXiv 2611.25671)](https://arxiv.org/abs/2611.25671) | Memory of real transitions with selective readout; controlled history interventions show predictions depend on earlier evidence with query observations and actions fixed. | Overlaps E01's matched-history method. | Abstract |
| CLWM (arXiv 2609.05834), above | Counterfactual collapse; separability metric tracks planning success. | Overlaps E01's metric. | Abstract |
| [Jeen, Bewley, Cullen, Zero-Shot Reinforcement Learning Under Partial Observability (RLC 2025, arXiv 2506.15446)](https://arxiv.org/abs/2506.15446) | Zero-shot RL after reward-free pretraining degrades under partial observability; memory-based architectures help. | Closest baseline for objectives withheld under partial observability (E01 B9). | Abstract |
| [Ni, Eysenbach, Seyedsalehi et al., Bridging State and History Representations: Understanding Self-Predictive RL (ICLR 2024, arXiv 2401.08898)](https://arxiv.org/abs/2401.08898) | Many state and history abstractions share a self-predictive basis; analysis of stop-gradient; minimalist algorithm for POMDPs. | Theory for E01's predictive-state baselines. | Abstract |

### Foundations and adjacent work

| Reference | Relevance | Check level |
|---|---|---|
| [Subramanian et al., Approximate information state for approximate planning and RL in partially observed systems (JMLR, arXiv 2010.08843)](https://arxiv.org/abs/2010.08843) | Sufficient history summaries with bounded loss; reward-dependent. | Abstract |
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
| [Bhargava & Barrento, MEMAUDIT (arXiv 2605.02199)](https://arxiv.org/abs/2605.02199) | Exact oracle evaluation of budgeted memory writing before queries are known (LLM memory); relevant to round 7. | Abstract |
| [Penzkofer et al., CORA (arXiv 2611.40967)](https://arxiv.org/abs/2611.40967) | Fixed recurrent memory on MiniGrid MemoryS11 with probing. | Abstract |

## Prior discussion leads

Carried forward from discussions. On 2026-12-09 every arXiv identifier below was resolved through the arXiv API and its title matched the name given; abstracts were read for those marked *(abstract)*. This is not an assessment of their claims.
- AD-E2E-JEPA: https://arxiv.org/abs/2609.34085 (user-supplied); LRC-JEPA: https://arxiv.org/abs/2609.34375 *(abstract)*; H-JEPA: https://arxiv.org/abs/2610.06805 *(abstract)*; PAST-WM: https://arxiv.org/abs/2612.06840 *(abstract; persistent action-consequence states, close to the project framing)*.
- D-JEPA: https://arxiv.org/abs/2609.24749 *(abstract; "decision-local prediction gap")*; CALI: https://arxiv.org/abs/2612.07779 (now a mandatory comparison, above); controlled world-model identifiability: https://arxiv.org/abs/2607.22430.
- LATER: https://arxiv.org/abs/2611.25671 (now a mandatory comparison, above); LeMémoire: https://arxiv.org/abs/2611.38780 *(abstract)*; Later-Use Memory: https://arxiv.org/abs/2612.11121 *(abstract; deciding what to keep before the question arrives, streaming video)*.
- Olaf-World: https://arxiv.org/abs/2602.10104; cross-world action transfer: https://arxiv.org/abs/2612.06101.
- [MIRAGE](https://kyutai.org/mirage), [JoyAI-VL-Interaction](https://github.com/jd-opensource/JoyAI-VL-Interaction), Thinking Machines interaction models (**no source identified**), [VL-JEPA](https://arxiv.org/abs/2512.10942).
- Still to search: rate-distortion, reward-free exploration, bisimulation, information complementarity, active perception, finite-memory control, compositional dynamics and cross-embodiment transfer.

## Review process

For each close competitor record exact citation/version, training objective, observability, supervision, capacity, data, intervention support, held-out split, metrics, available code, limitations, and whether it invalidates a proposed contribution. Follow citations backward and forward. Search adjacent fields and negative evidence. Extend this register when a specific experiment or hypothesis requires it; do not claim exhaustive coverage.
