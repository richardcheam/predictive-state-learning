# S03 — Successor features and transfer across rewards
2026-12-12. Scientific study, not original research. Source: André Barreto, Will Dabney, Rémi Munos, Jonathan J. Hunt, Tom Schaul, Hado van Hasselt, David Silver, *Successor Features for Transfer in Reinforcement Learning*, NIPS 2017, [arXiv:1606.05312v2 (2018-04-12)](https://arxiv.org/html/1606.05312v2). Inspected original HTML main sections 1–5, relevant related work/conclusion, Theorems 1–2 and Appendix A proof passages. Full experiment appendix and implementation not audited; no replication.

## Assumptions and decomposition (paper equations 1–5)
Fixed MDP state/action spaces, transition kernel p, discount 0<=gamma<1, and transition feature map phi(s,a,s') in R^d. Tasks differ only in reward weights w: expected reward r_w(s,a,s') = phi(s,a,s')^T w. The family of representable rewards is the linear span of the fixed features, not necessarily every conceivable reward. For a fixed policy pi, define psi^pi(s,a) = E_p,pi[sum_{k>=0} gamma^k phi(S_k,A_k,S_{k+1}) | S_0=s,A_0=a]. After the initial action, future actions follow pi. For bounded features, linearity of expectation gives Q_w^pi(s,a)=psi^pi(s,a)^T w. A new w does not require relearning psi for the same policy and dynamics. The new reward weights must be given or estimated; the old policy need not remain optimal. SF is a policy-specific expectation, not a full distribution over futures or a general state representation.

Recursive expectation form: psi^pi(s,a)=E_{s'~p, a'~pi}[phi(s,a,s')+gamma psi^pi(s',a')]. A vector TD target can use a sampled transition and next action. Features may be provided or learned from reward-prediction supervision; arbitrary learned features need not span unseen tasks.

## Pedagogical example (independent calculation)
For a given initial state-action, suppose two continuations have exact expected discounted feature counts psi^pi1=(4,1), psi^pi2=(1,3) for collecting red and blue objects. Reward w=(2,0) values them at 8 and 2; w=(0,2) values them at 2 and 6; w=(1,1) values them at 5 and 4. Same predictive quantities, different evaluation. These are assumed SFs, not measured data; this example demonstrates revaluation, not the GPI guarantee. If a third feature such as energy use is absent and cannot be expressed as a linear combination of the two, the stored counts are insufficient to evaluate a new energy-dependent reward.

## Generalized policy improvement (paper Theorem 1, eqs. 6–8)
For stored policies pi_i evaluated under the same new reward, approximate action-value functions Qtilde_i with uniform error <=epsilon over all state-action pairs and all i. Define pi_GPI(s) = argmax_a max_i Qtilde_i(s,a). Then Q^pi_GPI(s,a) >= max_i Q^pi_i(s,a) - 2 epsilon/(1-gamma). For exact Q, this dominates every stored policy evaluated on the target task, but need not be optimal among all possible policies. It is not simply picking an entire old policy or replaying a stored action sequence; it can choose at every state.

Independent exact-case proof sketch: let M=max_i Q_i pointwise. With greedy pi_GPI, T^{pi_GPI}M(s,a)=r(s,a)+gamma E_{s'}[max_b M(s',b)] >= T^{pi_i}Q_i(s,a)=Q_i(s,a) for every i. Hence T^{pi_GPI}M>=M; monotonicity and contraction imply repeated applications converge to Q^pi_GPI>=M. Approximation penalty is covered by the paper's Appendix A proof. The result requires uniform errors, not an average validation MSE; no generic guarantee of improvement over a previously formed GPI policy from a subset is inferred.

## Transfer bound (paper Theorem 2, eq. 10)
For source-optimal policies pi_j^*, shared fixed dynamics and reward features, target-task optimal action value Q_w^*, uniformly accurate cross-task Q approximations as above, and phi_max bounding the norm of the expected one-step feature vector, the regret of GPI is bounded pointwise by
Q_w^*(s,a)-Q_w^GPI(s,a) <= 2/(1-gamma) [phi_max min_j ||w-w_j|| + epsilon]
(use Euclidean norm here). Appendix A uses a bound on expected reward differences (Lemma 1) and Cauchy-Schwarz, then applies Theorem 1. This captures reward similarity and approximation quality; can be loose. It does not apply to a changed transition kernel. Feature scaling/basis affects the interpretation of weight distances.

## Paper-reported empirical evidence
Four-room navigation: changing object rewards over 250 tasks, 20,000 transitions each; provided or learned reward features, SFQL compared to Q-learning and probabilistic policy reuse. Authors report higher returns. Reacher: 12 target locations, train on 4, test on remaining 8, DQN comparison; feature vector includes negative distances to all 12 target regions, so unseen goals are within a supplied feature family. Authors report improved transfer; not arbitrary unseen reward features or dynamics. An automated summary of Appendix B.2.2 (not verbatim) says rewards and features use 1-delta rather than -delta, so rewards stay positive. No independent rerun or exhaustive statistical audit.

## Connection to the programme (interpretation)
S01: preserve predictive distinctions over covered futures; S02: preserve selected Bellman updates; S03: separate fixed-policy expected future feature accumulation from reward weights, and reuse the evaluations in policy improvement. PSRs describe future tests across actions; SFs summarize a particular continuation policy. Neither arbitrary latent features nor action retrieval from JW01 automatically provide successor features. The reward span and policy library delimit transfer even with perfect prediction. Our long-term interest includes acquiring information about a physical object or altered dynamics, which is not solved by this fixed-dynamics guarantee.

## Next checkpoint S04
Study observability and identifiability when the transition kernel changes (not another benchmark search). Start with a simple analytical physical example: m dv/dt = -b v after release, observable v(t)=v0 exp[-(b/m)t]. Different (m,b) with equal b/m have identical release trajectories, but a known applied force gives different acceleration. Distinguish parameter identifiability from prediction equivalence under a particular interaction repertoire, and from transfer of the previously learned reward features. This is a pedagogical example, not a novelty claim or proposed experiment. Before choosing papers, verify the specific question and primary sources. Open exercise: can exact SFs for one environment be reweighted to predict the same features after friction changes? Under what invariance would that remain valid? Owner has not submitted exercise answers. No training, experiment, paid compute or reopening authorized.

## Claude review (2026-12-12, at f617293)
I checked the following against arXiv 1606.05312v2:
- Theorem 1, eq. 8, with uniform error assumption eq. 6: confirmed.
- Theorem 2, eq. 10, with phi_max = max_{s,a} ||phi(s,a)|| in the adopted inner-product norm: confirmed.
- The four-room setup (250 tasks, reward change every 20,000 transitions): confirmed.
- The Reacher setup (12 tasks, 4 for training; features are negated distances to the 12 target centres): confirmed.

The exact-case GPI proof sketch and the revaluation arithmetic are correct. No changes to the interpretation.
