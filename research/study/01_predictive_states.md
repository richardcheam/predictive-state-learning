# S01 — Predictive representations of state
2026-12-12. Study note, not original research. Source: Michael L. Littman, Richard S. Sutton, Satinder Singh, *Predictive Representations of State*, NIPS 2001, [original proceedings PDF](https://proceedings.neurips.cc/paper_files/paper/2001/file/1e4d36177d71bbb3558e43af9577d70e-Paper.pdf), sections 1–3, equations 1–4, Theorem 1 and Lemma 1. Substantive text inspected and equations/proof checked visually. The paper treats discrete controlled systems and prediction, not explicit rewards.

## Core idea (paper)
A state can be a vector of probabilities of selected future action-observation tests rather than a distribution over hypothesized hidden states. In a linear PSR all test probabilities are linear readouts of that vector. A finite n-state POMDP admits a linear PSR with at most n tests (Theorem 1); the construction starts with a known POMDP. Generalization and easier learning were proposed benefits, not established empirical results.

## Mathematical notation and derivation (our exposition)
History h = (a1,o1,...,ak,ok). A test t=(a'_1,o'_1,...,a'_l,o'_l) specifies actions to take and observations whose joint occurrence is predicted. P(t|h) is the probability of those observations conditional on that history with the future actions fixed by intervention; it is not the probability that a behavior policy selects those actions.
For core tests Q=(q1,...,qd), let p(h)=[P(q1|h),...,P(qd|h)] be a row vector.
Sufficiency: for every test t, P(t|h)=f_t(p(h)). Linear case: P(t|h)=p(h)m_t, with column m_t.
After an actual action-observation pair (a,o), by the conditional probability identity:
P(q_i|hao)=P(ao q_i|h)/P(ao|h), for P(ao|h)>0.
If M_ao contains columns m_{ao q_i}, then p(hao)=p(h)M_ao/(p(h)m_ao). The readout is linear, but the normalized update generally is not.

Proof in consistent column-vector notation: let b(h) be a row belief over n hidden states, B_ao=T^a O^{a,o}, and u(t)=B_{a1,o1}...B_{al,ol} 1 (column). P(t|h)=b(h)u(t). All u(t) lie in R^n. Choose a basis U of their span, so u(t)=U m_t. Then p(h)=b(h)U and P(t|h)=p(h)m_t. To construct the span with a known POMDP, the paper searches independent one-step extensions from the empty test; closure under left multiplication by B_ao implies all longer tests lie in the same span. This bounds the number of predictions, not the number of bits, neural parameters, or samples needed to learn them.

## Independent pedagogical example (not a result of the paper)
A static hidden type H or L, prior P(H)=0.5. Probe observation + occurs with probability 0.8 under H and 0.2 under L. A different test, lift with a fixed force and observe success, has probability 0.1 under H and 0.9 under L. Assume conditional independence given type, no physical change from tests, fixed dynamics. Let z=P(H|h). The one-step probe prediction is x=0.2+0.6z. Lift prediction is y=0.9-0.8z. Thus y=7/6-(4/3)x, an affine function (linear if include constant 1).
Initially x=0.5, y=0.5. After +, Bayes gives z=0.8, x=0.68, y=0.26. After two + observations z=16/17, x=13/17 approx 0.765, y=5/34 approx 0.147. (Check: lift is 0.9-0.8*(16/17)=0.1470588.) With x alone and a known mapping the belief is recoverable; no need to store the observation sequence. The constant plus x form a linear predictive representation for this two-type model. If the two probe likelihoods were equal, probe evidence alone would not reveal type. This is a distinction between observability and learned representation failure.

## Relation to JEPA and our programme (interpretation)
JEPA commonly learns a latent target and predictor, rather than explicit probabilities of all action-observation tests. A small prediction loss on sampled latent targets does not establish exact predictive sufficiency over all future actions. This explains why LP01/02 numerical alignment is not sufficient evidence for useful planning; it does not explain the causal mechanism of their failures. A perfect PSR is tied to the specified observation/action process. New rewards that are functions of covered future observations can be evaluated from their distributions (with suitable planner); new hidden rewards, actions, sensing modalities or physical dynamics need additional assumptions or evidence. The 2001 theorem supplies no guarantee of zero-shot transfer under dynamics changes, finite-sample learning or compact finite-bit memory.

## Exercise to discuss next
For two positive-probability histories h1,h2 that have identical test probabilities for every allowed future action sequence, can any decision based only on future action-observation trajectories distinguish them in expected utility? What if a new reward depends on a hidden property that never affects observations under the available actions? Explain the difference between predictive equivalence and decision equivalence. Then read Grimm et al., The Value Equivalence Principle for Model-Based Reinforcement Learning (2011.03506) before claiming anything about its theorem.

Status: initial lesson prepared; exercise not yet answered by owner. No empirical tests, training, expenditure or original contribution.
