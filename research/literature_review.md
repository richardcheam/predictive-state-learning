# Literature register

Initial reference register, not a systematic review. The first six entries were checked against bibliographic/abstract or project sources when preparing this record; this does not establish implementation fidelity or reproduce results. No paper here establishes our novelty.

| Reference | Why it matters | Check level |
|---|---|---|
| [Littman, Sutton, Singh, Predictive Representations of State (2001)](https://proceedings.neurips.cc/paper_files/paper/2001/hash/1e4d36177d71bbb3558e43af9577d70e-Abstract.html) | Action-conditioned multistep predictions as state; foundational overlap. | Abstract |
| [Lehnert, Littman, Frank, Reward-predictive representations generalize across tasks in reinforcement learning (2020)](https://doi.org/10.1371/journal.pcbi.1008317) | Task transfer through reward-predictive abstraction. | Abstract |
| [Learning State Representations from Random Deep Action-conditional Predictions (2021)](https://proceedings.nips.cc/paper_files/paper/2021/hash/c71df24045cfddab4a963d3ac9bdc9a3-Abstract.html) | Random general value functions; strong auxiliary-prediction baseline. | Abstract |
| [LeWorldModel (2026)](https://arxiv.org/abs/2603.19312) | End-to-end latent prediction with anti-collapse regularization; lightweight baseline inspiration. | Abstract/project |
| [Learning Counterfactual World Models for Embodied Reasoning under Partial Observability (2026)](https://arxiv.org/abs/2609.05834) | Recurrent belief state and counterfactual contrastive objective; close overlap. | Abstract via indexed sources |
| [Toward Physically Grounded JEPA World Models for Goal-Conditioned Robotic Planning (2026)](https://arxiv.org/abs/2609.03565) | Inverse dynamics and state alignment; additional supervision changes comparison. | Abstract |

Environment documentation: [MiniGrid](https://minigrid.farama.org/) and [repository](https://github.com/Farama-Foundation/Minigrid). Mission strings and full-observation wrappers require explicit leakage controls.

## Prior discussion leads — reverify before citing
The following are candidate references carried forward from discussions, not newly verified bibliographic facts or accepted findings. Resolve identifiers and versions against primary sources, inspect methods and compare assumptions before making claims. If a link is incorrect, correct the record transparently.
- AD-E2E-JEPA: https://arxiv.org/abs/2609.34085 (user-supplied); LRC-JEPA: https://arxiv.org/abs/2609.34375; H-JEPA: https://arxiv.org/abs/2610.06805; PAST-WM: https://arxiv.org/abs/2612.06840.
- D-JEPA: https://arxiv.org/abs/2609.24749; CALI: https://arxiv.org/abs/2612.07779; controlled world-model identifiability: https://arxiv.org/abs/2607.22430.
- LATER: https://arxiv.org/abs/2611.25671; LeMémoire: https://arxiv.org/abs/2611.38780; Later-Use Memory: https://arxiv.org/abs/2612.11121.
- Olaf-World: https://arxiv.org/abs/2602.10104; cross-world action transfer: https://arxiv.org/abs/2612.06101.
- [MIRAGE](https://kyutai.org/mirage), [JoyAI-VL-Interaction](https://github.com/jd-opensource/JoyAI-VL-Interaction), Thinking Machines interaction models, [VL-JEPA](https://arxiv.org/abs/2512.10942).
- Search value-directed POMDP compression, rate-distortion, successor features, reward-free exploration, bisimulation, information complementarity, active perception, finite-memory control, compositional dynamics and cross-embodiment transfer.
- Alternative benchmarks: POPGym, POPGym Arcade, Memory Gym. Compare task semantics before adopting.

## Review process
For each close competitor record exact citation/version, training objective, observability, supervision, capacity, data, intervention support, held-out split, metrics, available code, limitations, and whether it invalidates a proposed contribution. Follow citations backward and forward. Search adjacent fields and negative evidence. Extend this register when a specific experiment or hypothesis requires it; do not claim exhaustive coverage.
