# S04 — Physical dynamics, observability and identifiability
2026-12-12. Scientific study, not original research. Experiments remain paused.

## Sources and reading level
- Alejandro F. Villaverde (2025), [Employing Observability Rank Conditions for Taking into Account Experimental Information a priori](https://doi.org/10.1007/s11538-025-01415-3), Bulletin of Mathematical Biology 87:39. Original publisher HTML: introduction, sections 2.1–2.4 (definitions, rank conditions, augmented observability, practical identifiability) and input-constraint discussion inspected. Not a complete theorem/proof audit.
- Villaverde, Barreiro & Papachristodoulou (2016), [Structural Identifiability of Dynamic Systems Biology Models](https://doi.org/10.1371/journal.pcbi.1005153), PLOS Computational Biology 12(10):e1005153. Original publisher HTML: abstract and sections on local/global observability, augmented-state identifiability and identifiable parameter combinations inspected. Applications not reproduced.
- Wagenmaker, Simchowitz & Jamieson (2021), [Task-Optimal Exploration in Linear Dynamical Systems](https://proceedings.mlr.press/v139/wagenmaker21a.html), ICML 2021. Proceedings abstract checked only: task-dependent exploration, lower bounds and experiment design under linear-dynamical-system assumptions. Deeper study deferred; no theorem imported into our example.

## Resolve S03 exercise (assistant explanation, not an owner answer)
For fixed policy pi and transition feature map phi, successor features psi_p^pi depend on the transition kernel p through both one-step expected features and the future occupancy distribution. Reweighting w changes which features count, not the distribution itself. Under p_new, psi_new^pi need not equal psi_old^pi, even if phi is unchanged. Exact reuse for all linear rewards is valid if these expected discounted feature vectors coincide for the relevant state-action pairs; for a single target reward, the weaker condition (psi_new-psi_old)^T w=0 suffices for that policy's value. This does not imply the old policy is optimal or that the original GPI bound covers a dynamics shift.

## System-theoretic distinction (sources above)
Write dx/dt=f(x,u,theta), y=g(x,u,theta), with known inputs u, unknown time-varying state x and fixed unknown parameters theta. Observability concerns reconstructing state from the input-output process. Structural identifiability concerns distinguishing parameters with ideal measurements, relative to the model, allowed inputs, observation mapping and initial-condition assumptions. Practical identifiability concerns finite/noisy data and conditioning. Local identifiability does not imply global uniqueness. One approach for analytic systems augments x with theta, with dtheta/dt=0, then uses a Jacobian of output Lie derivatives to test local observability/identifiability under applicable regularity conditions. The rank tests are not generic neural-latent guarantees.

## Independent worked example: a known family, unknown mass and linear drag
Assume exact 1D dynamics m dv/dt = F(t)-b v(t), m,b>0, measured velocity, calibrated applied force F, known initial v. This is idealized viscous drag, not Coulomb friction or actual Push-T contact. Let alpha=b/m, beta=1/m. Then dv/dt=-alpha v+beta F.

Release experiment: F=0, v(0)=1 m/s. v(t)=exp(-alpha t). For (m,b)=(1 kg,1 kg/s) and (2 kg,2 kg/s), the complete release trajectory is identical, v(t)=exp(-t). One can recover alpha from ideal nonzero velocity data, but cannot recover m or b separately. Scaling (m,b) to (c m,c b), c>0, leaves all release trajectories unchanged. Infinite repetitions of the same kind do not remove that ambiguity. If all observations start and remain at rest, even alpha cannot be recovered.

Force experiment: from rest, apply known constant F=1 N. For alpha>0, v(t)=F/b (1-exp(-alpha t)). Initial acceleration is F/m; at t=1 s, velocities are 0.6321 m/s and 0.3161 m/s for the two worlds. Given alpha and beta, recover m=1/beta and b=alpha/beta. The same known dynamics family is retained, but a new intervention identifies the missing quantity. If the force is not calibrated, force/mass can be confounded. An action command is not necessarily a known applied force.

## Linear algebra view (our derivation)
At sampled times, ideal measured derivative d_k=dv/dt(t_k) and regressors R_k=(-v(t_k),F(t_k)) give d=R [alpha,beta]^T. During release the second column is zero, so rank at most one; no amount of such data determines beta. For generic release observations with v nonzero and a known nonzero force observation, two independent rows give rank two and unique alpha,beta within the assumed family. E.g. rows (-1,0) and (0,1). With independent Gaussian noise on d and exactly known regressors R, the Fisher information is R^T R/sigma^2 and the covariance of least squares under full rank is sigma^2 (R^T R)^(-1). Near-collinearity produces practical uncertainty. This illustrative noise model is not valid automatically for derivatives estimated from noisy velocity; integral formulations or proper state-space estimators may be preferable. This is not a general nonlinear identifiability proof.

## Decision consequence (independent toy calculation)
Want v(1)=1 m/s from rest using one constant force over one second, no feedback, success tolerance +/-0.2 m/s, equally likely two worlds above after identical release data. Let c=1-exp(-1). Required F in world A is 1/c ~=1.582 N; world B 2/c ~=3.164 N. Success force intervals A=[0.8/c,1.2/c] and B=[1.6/c,2.4/c] do not overlap. Thus no constant force decision (even randomized independently of hidden world) succeeds with probability above 1/2 without extra information. A noiseless calibrated force probe from rest identifies the world via acceleration; with a reset to rest, known model and feasible forces, the appropriate constant force succeeds in both worlds. This deliberately constructed example illustrates a bound, not a discovery or benchmark. With feedback during execution, alternative controls, side cues or a different success tolerance the bound may not apply.

## What should be learned?
A system could learn a predictor specialized to release, learning alpha only; that is fully adequate within the restricted intervention set. It need not explicitly encode mass to succeed there. Transfer to known-force pushing demands a distinction that release cannot provide. The problem is not model capacity if no evidence distinguishes the worlds. Conversely, if informative past interactions exist but a representation erases their distinguishing evidence, that is a representation/retention failure. Distinguish:
1. Data identifiability given intervention and observation design.
2. Representation availability given the actual history (including uncertainty).
3. Functional use of the encoded knowledge by a predictor/planner.
4. Transfer to a changed intervention, goal or dynamics family.
A failure at a later stage is not proof of failure at an earlier one.

## Informative exploration and our scope
Wagenmaker et al. (2021) explicitly study choosing exploration that improves task decisions rather than uniformly estimating all parameters; the primary abstract establishes this scope, not a new claim for neural world models. Our toy example distinguishes information value relative to future action choice from raw predictive change. This relates to WM01-A: that negative result concerns its selected model-side ranking signals versus heuristics under that protocol; it does not demonstrate that hidden damping is unidentifiable, absent from the model's representation, or impossible to acquire. Full parameter identification is not required if a coarser combination suffices for the downstream decision. Nor is a latent required to match the human physical parameter basis.

## Next checkpoint S05
Multimodal acquisition and persistence: when does an additional sensor actually provide complementary evidence about a task-relevant physical property, and when should that information persist? Study conditional information, Bayesian fusion, conditional independence and sensor reliability; connect to prior rejected tactile benchmarks without reopening them. Exercise: if vision already identifies alpha but not beta, and a tactile force sensor measures the actual force during contact, what additional observation/excitation is needed to infer beta? What if tactile force is redundant given the calibrated command? After contact ends, what should remain in the agent's state if the property is static versus changing? Owner has not submitted exercise answers. No new experiments, implementation, paid compute or benchmark search authorized.

## Claude review (2026-12-12, at f617293)
I recomputed the numbers and they are correct:
- v(1) = 0.6321 and 0.3161 m/s.
- Required forces 1/c and 2/c.
- Disjoint success intervals [1.266, 1.899] N and [2.531, 3.797] N, so success is at most 1/2 without further information.
- The rank-one release regressor.
- The S03 exercise condition (psi_new - psi_old)^T w = 0.

The stage distinction (identifiability, availability, use, transfer) is sound. I did not open the cited sources; these points are mathematical checks only. One caution for later use: an informative probe changes the state, so the decision example relies on its stated reset-to-rest assumption. Without a reset, probing and acting must be planned together.
