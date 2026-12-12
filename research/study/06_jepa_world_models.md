# S06 — JEPA and world models through the scientific foundations
2026-12-12. Scientific study, not original research. Experiments remain paused.

## Sources and reading level
- Assran et al. (2023), [I-JEPA](https://arxiv.org/abs/2301.08243), original PDF abstract and pages 4–5 (one-based), including masking, prediction loss, EMA and classification table, inspected visually.
- Assran et al. (2025), [V-JEPA 2](https://arxiv.org/html/2506.09985v1), original HTML v1, sections 2.1, 3.1–3.2 and selected passages/tables of 4.2–4.3 inspected.
- Balestriero & LeCun (2025), [LeJEPA](https://arxiv.org/html/2511.08544v3), original HTML v3, abstract, sections 3.1–3.2 and 5.1–5.2 passages inspected. The full theoretical proofs and experimental suite were not audited.
- Terver et al., [What Drives Success in Physical Planning with Joint-Embedding Predictive World Models?](https://arxiv.org/html/2512.24497v4), v4 dated 2026-09-02. Original HTML sections 3–5 selected passages on planning cost, design-choice table, rollout training, proprioception, context and encoder comparisons inspected. This version is a study reference; the JW01 archive fixes its own upstream checkpoint/config/commit. Do not silently substitute the new paper version or its recommendations for the archived configuration. No replication.

## Resolve S05 exercise (assistant explanation; not an owner answer)
For a fixed target embedding Z, if its conditional distribution given the available visible state X and training action A is independent of earlier tactile evidence T, then E[Z|X,A,T]=E[Z|X,A]. An unrestricted squared-loss optimal predictor does not require T to attain its optimum; similarly the conditional distribution, and optimal L1 median set, are unchanged. This assumes the relevant conditioning is actually available and the independence holds for the covered training distribution. The encoder may still retain T through other objectives, inductive biases or excess capacity; the absence of an incentive is not proof of absence. If a later action, target, or reward exposes a distinction conditional on X,A that T resolves, retention may become useful. No guarantee that the evidence identifies the distinction or that a learned predictor exploits it. Changing action coverage can break the original conditional independence.

## Core distinction and actual objectives
Generic schematic: context encoding f_theta(x), target encoding f_bar_theta(y), prediction g_phi(f_theta(x),c), loss d(predicted,target), with c specifying masks, actions or other conditioning. The family of architectures is broader than any particular loss or anti-collapse mechanism.
- I-JEPA predicts target-region embeddings from context patches and positional mask information, using squared Euclidean loss and an EMA target encoder; not a controlled dynamics model.
- V-JEPA 2 pretraining predicts masked spatiotemporal patches, L1 loss with stop-gradient and EMA target weights (Eq. 1). V-JEPA 2-AC freezes the encoder, encodes frames independently and predicts next embeddings using the history of embeddings, end-effector states and actions. Its Eq. 2 teacher-forcing L1 loss is combined with a two-step L1 autoregressive loss (Eqs. 3–4). Goal planning minimizes terminal embedding L1 distance (Eq. 5), executes an action and replans. Robot pick-and-place tests use supplied subgoal images; limitations include camera positioning and long-horizon error/search complexity. Reported zero-shot task performance is not arbitrary dynamics transfer or memory sufficiency.
- LeJEPA combines multiview agreement and SIGReg (Eq. 9; weighting lambda on regularizer). SIGReg uses sketched univariate distribution tests to encourage isotropic Gaussian embeddings. The theoretical motivation concerns specified probing estimators, geometry and constraints, not information sufficiency for arbitrary physical tasks. No universal guarantee of optimization success or content is inferred.
- JEPA-WMs v4 compares frozen visual encoders, predictor and planning designs; paper reports advantages for DINO encoders on its tested tasks, proprioception and multi-step training, with context and rollout optima varying by task. Its planning cost includes a visual and optionally weighted proprioception component (Eq. 2); the optimizer/cost are independent choices. CEM and L2 are competitive choices on its tests. The term JEPA-WM does not imply the visual encoder itself was trained by JEPA.

## Independent derivation: point prediction is not predictive sufficiency
With a fixed square-integrable target Z and information C, for any deterministic g,
E[||Z-g(C)||^2|C] = tr Cov(Z|C) + ||E[Z|C]-g(C)||^2.
The optimal unconstrained predictor is the conditional mean. For elementwise absolute loss, conditional medians minimize expected loss. These are point estimates, not complete conditional distributions. Jointly trainable targets may change the represented content; the derivation is conditional on the target map. JEPA in general can use additional latent variables or stochastic predictors; the limitation concerns the deterministic point objectives considered here.
For a fixed goal vector z_g, E||Z-z_g||^2 = ||E Z-z_g||^2 + tr Cov(Z). Hence minimizing the distance of the predicted mean can differ from minimizing expected outcome error or maximizing success probability.
Toy example: action A yields scalar outcome -1 or +1 equally; action B yields +0.05 deterministically; goal 0, success tolerance +/-0.1. Exact means 0 and 0.05; squared mean-distance 0 and 0.0025, expected squared error 1 and 0.0025, success 0 and 1. Mean-based planning prefers A, actual success prefers B. This is a deliberately constructed counterexample, not a failure measured on JW01 or a claim that all latent means are physically invalid.

## Anti-collapse is not content sufficiency
For joint trainable encoders and predictor with only squared alignment, constant encodings and constant output can achieve zero loss. EMA/stop-gradient change training dynamics but do not logically exclude every constant solution. A frozen nonconstant encoder keeps the training target fixed but may be insufficient for particular tasks.
A noncollapsed isotropic embedding can encode task-irrelevant content: if observations contain an independent background X~N(0,I) and property Theta, z=X has the desired marginal distribution yet I(z;Theta)=0. This counterexample concerns marginal regularization only; it is not a claim that this is a global optimum of the full LeJEPA objective on arbitrary data. Whether the predictive term pressures retention of Theta depends on the data, target, context and interactions. Geometry and information content are distinct.

## Dynamics and planning: three separate conditions
In a simplified Markov latent model z_t=f(h_t), predicted z_{t+1}=g(z_t,a_t), autoregression uses predicted states instead of the next actual observation's embedding. Teacher forcing trains with actual context; rollout training can expose the predictor to its own errors. If one-step discrepancy on the actual embedded path is at most delta and the predictor is L-Lipschitz in the state for the fixed action, then e_{t+1}<=L e_t+delta, and e_H<=L^H e_0+delta sum_{k=0}^{H-1} L^k. For L=1 and e_0=0 the bound is H delta; L>1 permits exponential upper bounds, not a claim that actual errors must grow exponentially. Context-dependent/stochastic models require an appropriately augmented formulation or a different bound.
Planning additionally needs a score that ranks physical outcomes in a task-relevant way. Terminal latent distance is a proxy, not a guaranteed value function. Even good scores require adequate action search and execution/feedback. Representation insufficiency, forecast error, scoring error and optimization failure are separable. The archived JW01 experiment had substantial success and strong final-cost association with success on its 96 queries, but did not isolate causal failure mechanisms, establish calibration, or test shifted goals/dynamics.
A finite context window can infer local motion; it need not retain evidence from distant past contact. A recurrent memory is not automatically a sufficient belief state. For a PSR-style guarantee one would need coverage of the relevant action-observation distributions. For decision sufficiency one needs the relevant utility/planning family. Anti-collapse, lower prediction loss and probe accuracy alone do not prove these.

## S01–S06 synthesis and next checkpoint S07
- S01: define sufficient predictions and their domain; equivalence is between histories.
- S02: value-equivalent models preserve selected Bellman updates; equivalence is between models, not directly the same relation as S01.
- S03: separate fixed-policy predicted feature counts from reward weights; no general dynamics-shift guarantee.
- S04: identifiability depends on observations/interventions; no model recovers unavailable evidence by training harder.
- S05: complementary sensory evidence may resolve ambiguities; retention and revision depend on object identity and dynamics.
- S06: learned targets, geometry, point forecasts, rollouts and planning costs implement only parts of these requirements.
Next S07 is a scientific synthesis and focused problem formulation, not Round 50 or an automatic new experiment. Identify a precise unresolved limitation, an important consequence, closest prior art and a falsifiable alternative explanation before considering a method. Do not claim novelty from the illustrative counterexamples (standard probability/control facts), reopen closed experiments, search another benchmark by default, or approve a new implementation. The owner has not supplied exercise answers; no mastery inferred. No training, compute, or expenditure in S06.

## Claude review (2026-12-12, at 547f1c0)
Mathematical checks; the I-JEPA, V-JEPA 2, LeJEPA and JEPA-WMs source passages were not re-verified by me.
- The bias-variance identity is correct, and so is the goal-distance identity E||Z-z_g||^2=||EZ-z_g||^2+tr Cov(Z).
- The toy example is correct: mean distances 0 and 0.0025, expected squared error 1 and 0.0025, success 0 and 1.
- The rollout bound e_{t+1}<=L e_t+delta follows from the triangle inequality and Lipschitz continuity.
- The S05 exercise answer is correct: conditional independence leaves the conditional mean and median sets unchanged, so there is no incentive, but retention remains possible.
- The isotropic counterexample is correct.

No corrections. One caution for S07: the point-prediction and terminal-distance limitations are standard. Risk-sensitive, distributional and stochastic planning address them, so they cannot by themselves motivate a contribution.

