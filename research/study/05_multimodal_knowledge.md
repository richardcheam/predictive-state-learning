# S05 — Multimodal acquisition and persistent knowledge
2026-12-12. Scientific study, not original research. Experiments remain paused.

## Sources and reading level
- Cosma R. Shalizi, [Information Theory I, lecture 9](https://www.stat.cmu.edu/~cshalizi/dm/20/lectures/09/lecture-09.html), 2020 course. HTML passages on entropy, reduction in entropy, mutual information, conditional independence and conditional MI inspected. Standard definitions; not an original multimodal-learning paper.
- [Introduction to Robotics and Perception, section 4.4.2, The Bayes Filter](https://www.roboticsbook.org/S44_logistics_perception.html#the-bayes-filter). HTML prediction and measurement update (including eqs. 4.40–4.41) inspected. No numerical experiment reproduced.
- QuantEcon, [Blackwell's Theorem on Comparing Experiments](https://python.quantecon.org/blackwell_kihlstrom.html), sections 30.3.1–30.4 on the economic criterion, sufficiency and comparison theorem inspected. Secondary exposition, not the original Blackwell proof. Our simple value-of-information inequality below follows directly from optimizing over a larger policy class, without requiring the full theorem.

## Resolve S04 exercise (assistant explanation; not an owner answer)
In the known linear-drag family dv/dt = -alpha v + beta F, where alpha=b/m, beta=1/m, if alpha is known then beta=(dv/dt+alpha v)/F for a nonzero, calibrated actual applied force and measured velocity/acceleration. At rest beta=(dv/dt)/F. Tactile force alone need not identify beta, and observation noise, synchronization, force direction, unmodeled external forces and uncertainty in alpha matter in practice. If F is already determined by the available command and context, an exact duplicate force reading contributes no extra information. Once contact ends, information about a static property of the same tracked object can persist in a posterior; it should be revised when evidence or the physical property/identity changes. Probe actions may alter the world; the ideal reset in S04 is an explicit assumption.

## Conditional information (standard identities)
Let Theta denote task-relevant physical parameters, V visual observations, T tactile observations, C the already-known context (including intervention commands and relevant prior evidence). For discrete variables and log base 2:
I(Theta;T|V,C)=H(Theta|V,C)-H(Theta|V,T,C)>=0 (an expected uncertainty reduction).
Chain rule: I(Theta;V,T|C)=I(Theta;V|C)+I(Theta;T|V,C).
Zero conditional MI means conditional independence almost surely. Individual observed signals may increase posterior entropy even though the expected entropy reduction is nonnegative. For continuous variables prefer the conditional KL definition, with appropriate existence conditions, rather than subtracting potentially infinite differential entropies. Positive conditional MI establishes incremental information relative to a distribution/context, not necessarily causal identification, full task sufficiency, or benefit from a particular learned fusion method. Redundancy relative to a task/context is not intrinsic to a modality. Do not equate conditional MI with a unique formal synergy decomposition.

## Independent worked example (exact discrete model, not empirical)
Same ideal initial-acceleration model as S04, A=F/M. M=1 or 2 kg equally likely; unknown actual force F=1 or 2 N equally likely independently of M, conditional on fixed available context. Vision measures A exactly, touch measures F exactly; no drag contribution at rest. Joint table, each row probability 1/4:
| M | F | A |
|---|---|---|
| 1 | 1 | 1 |
| 1 | 2 | 2 |
| 2 | 1 | 0.5 |
| 2 | 2 | 1 |
Force alone has no marginal mass information because F is independent of M: I(M;F)=0. Acceleration identifies mass at A=0.5 or 2; at A=1 it leaves a fair two-way ambiguity. H(M)=1 bit, H(M|A)=0.5 bits, H(M|A,F)=0, so I(M;A)=0.5 bits, I(M;F|A)=0.5 bits, joint MI=1 bit. Touch can be useless on its own yet valuable when combined with vision. This is complementary conditional information, not a claim that the signals exhibit a particular partial-information decomposition.
For classifying mass, Bayes accuracy is 50% without evidence or force-only, 75% with acceleration-only, 100% jointly. If the task is S04's later constant-force decision with the same object, equal prior, disjoint success intervals, known drag ratio and calibrated later actuation, and state reset to rest, the same success values apply. For an objective invariant to mass, the extra information may have no decision value. This is an analytical teaching example, not a proposal for a benchmark.

## Fusion is not automatically independent likelihood multiplication
Exact Bayes update p(theta|v,t,c) proportional to p(theta|c) p(v,t|theta,c) = p(theta|c) p(v|theta,c) p(t|v,theta,c). Product p(v|theta,c)p(t|theta,c) is valid only under conditional independence V independent T given Theta,C. In the example acceleration and force are dependent even given mass (the former is a deterministic function of the latter and mass). Treating them as independent throws away the conditional information of F because its marginal likelihood p(F|M) is the same for both masses. An encoder that learns only marginally predictive properties from each sensor separately may discard a signal useful jointly. This is a risk, not a demonstrated failure of all separate encoders. Two conditionally independent noisy readings of the same property can also complement one another statistically; complementary does not require different physical quantities.
If both modalities were merely copies of one another, multiplying them as independent would double-count evidence. Correct inference needs a joint likelihood or adequate conditioning on nuisance variables, calibration and shared causes.

## Persistence as filtering (known-model baseline)
Let S_t=(X_t,Theta_t) be the augmented state including dynamic variables and properties; b_t(s)=p(S_t=s|h_t). With controlled Markov dynamics and a suitable measurement model:
prediction: b^-_{t+1}(s') = sum_s p(s'|s,a_t)b_t(s)
measurement: b_{t+1}(s') proportional to p(o_{t+1}|s',a_t)b^-_{t+1}(s').
Integrals for continuous state. This is a belief recursion, not a requirement to store raw frames forever. If a modality is absent, use the likelihood of available observations and the availability indicator if informative; marginalize missing readings, not treat them as physical zero. If no informative evidence arrives and the same static property persists, its marginal posterior remains unchanged. New informative observations can update it even without touch. When dynamics or identity change, propagate uncertainty using the transition model. For an independent 0.1 chance per step of replacing the object by a fresh object with P(heavy)=0.5, starting with P(heavy)=0.9 and no informative observations/identity cues, q_k=0.5+0.4(0.9)^k; if replacement probability zero, q_k=0.9 throughout. This is a toy model of uncertainty about identity or replacement, not spontaneous changes in the mass of a known object. The posterior may be sufficient for the modeled task, but different future models may require evidence discarded by this summary.

## Information versus decision value (independent derivation)
For a fixed one-shot action set and utility u(a,Theta), define B(C)=max_a E[u(a,Theta)|C]. Value of additional signal T conditional on C is E_T[max_a E[u(a,Theta)|C,T]|C]-max_a E[u(a,Theta)|C]>=0. Proof: the decision rule using T may always ignore it and choose the previous optimal action. This assumes free additional observation, unchanged state/action set/utility and optimal decision making. With acquisition cost or state changes, or a constrained/misspecified learned agent, net improvement is not guaranteed. Positive MI need not improve a particular decision, e.g. one action is optimal for both latent worlds. Conversely, an uncertain rare distinction may matter greatly for a specific loss. This is consistent with Blackwell comparison, not a claim that Shannon MI ranks arbitrary experiments for every decision problem.

## Relation to our programme
S01–S04 distinguished prediction, decision, reusable reward features, and evidence identifiability. S05 joins them: a sensory channel is useful in relation to available evidence, intervention, later state and task. Retention needs an appropriate temporal/identity model, not just a bigger embedding or always-on sensor. Explicit Bayesian filtering and explicit property memory are strong conceptual baselines, not original contributions. The ContactWorld/OpenViTac audits did not establish a natural post-contact dependency; current-contact fusion gains cannot by themselves establish retained tactile knowledge. No claims about their published policy shortcut effects or tactile performance beyond the archived audits. No benchmark searches, model proposals or new experiments in this lesson.

## Next checkpoint S06
Review modern JEPA/world models through S01–S05: learned targets, joint embeddings, latent predictions, anti-collapse, action conditioning, temporal state/memory and planning; distinguish empirical claims from guarantees. Read relevant original JEPA sources (start with I-JEPA, V-JEPA/V-JEPA 2 or the existing JEPA-WMs paper as appropriate) rather than assuming any learned latent is a sufficient belief or PSR. Exercise: if a vision-only target is independent of an earlier tactile property conditional on visible state under every training action, would minimizing its prediction loss require retaining that property? Under what later action/target or objective would it matter? Answer must distinguish incentive from possibility; learned encoders may still retain extra information. Owner has not submitted exercise answers. No training, compute, environment construction, experiment reopening or spend authorized.

## Claude review (2026-12-12, at 547f1c0)
Mathematical checks; I did not open the cited sources.
- The joint table and the entropy values are correct: H(M|A)=0.5, I(M;A)=0.5, I(M;F)=0, I(M;F|A)=0.5 bits.
- Bayes accuracies of 50/75/100% are correct.
- The naive-product argument holds: p(F|M) is constant, so the naive posterior equals p(M|A) and loses F's conditional information.
- The replacement recursion is correct: q_{k+1}=0.9q_k+0.05, giving q_k=0.5+0.4(0.9)^k.
- The value-of-information argument and the S04 exercise formula beta=(dv/dt+alpha v)/F are correct.

No corrections.

