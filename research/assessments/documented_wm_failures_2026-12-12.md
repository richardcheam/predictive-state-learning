# Documented failures of learned world models: initial evidence collection

2026-12-12. Evidence collection only, from two original papers. This is not experimental Round 50, not a research proposal, and not a benchmark selection. No architecture is proposed. Nothing was trained, downloaded or run, and there was no spend. Archived investigations stay closed.

## Sources and reading level

- **[V-JEPA 2]** Assran et al., *V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning*, arXiv 2506.09985. Only v1 exists (submitted 11 June 2025). HTML read: <https://arxiv.org/html/2506.09985v1>.
- **[JEPA-WMs]** Terver et al., *What Drives Success in Physical Planning with Joint-Embedding Predictive World Models?*, arXiv 2512.24497. This assessment uses v4 (2 September 2026). According to the changelog, v4 differs from v3 only by a funding acknowledgement. HTML read: <https://arxiv.org/html/2512.24497v4>.

**How the papers were read.** Both papers were read through a web-fetch subagent, not by me directly.
- A second pass asked for verbatim text of every cell and sentence that an observation below depends on. Those quotes are the basis here.
- The fetch tool's own summaries were unreliable: twice they reported "NOT FOUND" for text present in the verbatim page. Summaries were discarded wherever they conflicted with the verbatim text.
- Figures were read from captions and prose only. No values were read off plots.
- Some V-JEPA 2 numbers render as doubled tokens ("1.61.6", "55", "0.0750.075"). They are read as 1.6, 5 and 0.075, which matches the paper's prose elsewhere. They were not checked against the rendered maths. Numbers depending on this reading are marked *(rendering)*.
- No other paper was consulted.

**Categories used.** Only category A is treated as an established scientific failure.
- **A. Observed failure:** a measured result in the paper.
- **B. Engineering limitation:** a design constraint or cost.
- **C. Missing evaluation:** something not tested.
- **D. Speculative or future work.**

## Observations (category A)

Three observations are well supported. A fourth is weaker and is kept separate.

### O1. Better prediction or representation does not reliably give better planning

1. **Attempted.** Goal-conditioned planning with a frozen-encoder latent predictor and a CEM planner, using latent distance to a goal image as the cost. Environments: Point Maze, Wall, Push-T, Metaworld reach and reach-wall, Robocasa, and offline DROID [JEPA-WMs §5].
2. **What failed.**
   - **Lower validation loss is less strongly associated with success on some tasks.** The negative Spearman correlation between the validation metric "Vis emb L1 H=1" and smoothed success rate across training checkpoints, averaged over per-model correlations, is:

     | Environment | Mean correlation | Table |
     |---|---|---|
     | Push-T | 0.86 | 14 |
     | Wall | 0.81 | 15 |
     | Point Maze | 0.57 (per model 0.36 to 0.86) | 16 |
     | Metaworld | 0.47 (per model 0.24 to 0.69) | 13 |

   - **Equal prediction loss, different planning behaviour.** In Wall, feature- and sequence-conditioned predictors are compared at an equalised action ratio [App. G.1]. "Training and validation rollout losses are identical between methods". Yet "during planning, sequence-conditioned models occasionally select very high magnitude actions, while feature-conditioned models consistently choose moderate actions." The paper reports no success numbers for this comparison in text; the effect is shown in a figure.
   - **Scaling up hurts or does nothing in simulation.** "increasing encoder size (with predictor width) or predictor depth does not improve performance on simulated environments" [§5.2]. On Metaworld [Table 13, success-rate row, mean ± sd]:
     - base model: 29.7 ± 3.8
     - ViT-L model: 19.4 ± 5.8
     - the same model with proprioception: 39.2 ± 4.1

     For ViT-L, "the relative difference in embedding space distance to the goal is approximately ten times smaller … than in the ViT-S model" [App. G.1, Fig. 18]. On DROID, larger models do help [§5.2].
3. **Conditions.**
   - The correlation is weak on Maze and Metaworld and strong on Push-T and Wall.
   - The scaling failure appears in simulation but not on DROID.
   - All of these use one fixed planning configuration per environment (Table 10).
4. **Authors' explanation.**
   - "The validation prediction task is not fully aligned with the goal-conditioned planning task" [G.3].
   - For scaling, three hypotheses [§5.2]: saturation, planning being harder in larger embedding spaces, and fewer updates per parameter.
   - For the Wall conditioning effect: "We cannot provide a precise explanation of the underlying mechanism" [G.1].
5. **Established or suggested.**
   - The mismatch itself is measured.
   - The explanations are suggested. The only supporting measurement is the shrunken goal-distance contrast in ViT-L (Fig. 18), which is not linked to success by any intervention.
6. **Competing explanation the paper itself supplies.**
   - Planning hyperparameters are tuned once while the world model changes. App. F: "The success rate is very sensitive to these parameters, keeping the world model fixed". A different NG parameterisation means "success rate can drop by 20% on Wall, Maze and Push-T".
   - A model-dependent mismatch between the planner's settings and the scale of its cost could therefore produce the scaling and conditioning effects with no deficiency in the model. Uniform positive rescaling of the complete cost preserves the candidate ranking and therefore elite selection in rank-based CEM (Algorithm 1). A change in relative cost geometry, ties/precision, or weighting between cost components could affect selection; the reported distance contrast alone does not establish such a mechanism.
   - The paper does not retune the planner per model, so this alternative is not excluded.
7. **Why it matters beyond the benchmark.** Prediction loss is the training signal and the usual model-selection criterion for latent world models. If it does not rank models by downstream control, model development optimises a quantity only loosely tied to the goal.
8. **Unexplained.** Which property of a latent model and cost, beyond one-step prediction error, determines whether it can be planned with? And is the observed mismatch a property of the model, or of the interaction between the model and fixed planner settings?

### O2. Gradient-based planners collapse on latent costs where sampling planners succeed

1. **Attempted.** The same models and costs, optimised with Adam or GD instead of CEM [JEPA-WMs §5.2, Table 11].
2. **What failed.** Results for the paper's own model ("Ours"), L2 cost [Table 11]:

   | Environment | CEM | Adam | GD |
   |---|---|---|---|
   | Wall | 78.8 | 1.1 | 1.1 |
   | Push-T | 70.2 | 9.0 | 9.1 |
   | Maze | 83.9 | 17.7 | 17.7 |
   | DROID (offline Action Score, not success %) | 48.2 | 0.0 | 0.0 |
   | Robocasa reach | 25.4 | 0.0 | 0.0 |
   | Metaworld reach | 58.2 | 55.3 | 55.3 |

   Metaworld is the exception, where gradient planning is close to CEM. For the baseline DINO-WM model, Adam is even the best planner on Metaworld (62.0 on reach, 49.9 on reach-wall).
3. **Conditions.** Two-dimensional navigation, pushing, and real or transferred manipulation (DROID, Robocasa). Not Metaworld reaching.
4. **Authors' explanation.**
   - "GD gets stuck in local minima" [§5.2].
   - On DROID and Robocasa, the tasks lead "to multi-modal cost landscapes" [§5.2].
   - Wall failure modes are illustrated: the agent gets stuck at image borders, or runs into the wall instead of passing the door [Fig. 10].
5. **Established or suggested.** The failure is measured. The local-minima explanation is suggested and supported only qualitatively (Fig. 10); the landscape is not analysed.
6. **Reporting caveat.** The Adam and GD rows for "Ours" are identical in seven of eight columns. This may be coincidence or a reporting error, and is unverified.
7. **Why it matters.** A latent cost the planner cannot descend limits planning speed and horizon, because gradient planning is the scalable alternative to sampling. It also means a representation can predict well and still define a cost surface that is hard to optimise.
8. **Unexplained.**
   - Whether the authors' explanation of greedily reachable goals and smoother costs accounts for the Metaworld exception, as opposed to optimizer settings or other factors.
   - Whether the obstruction comes from the encoder geometry, from the predictor, from the L2 goal-distance cost, or from the task's true cost structure.

   I did not check how far this is already analysed in other work.

### O3. Systematic errors in the action-to-effect mapping under viewpoint and domain change

1. **Attempted.** Zero-shot robot control with V-JEPA 2-AC, from a single uncalibrated monocular camera, inferring action effects in the robot's frame [V-JEPA 2 §4.1–4.3, App. B.4]. Also zero-shot transfer from DROID to Robocasa [JEPA-WMs App. G.1].
2. **What failed.**
   - **Camera angle changes the inferred action frame** [V-JEPA 2 App. B.4]. Camera positions were swept between "roughly 35 degrees and 85 degrees" on 201-step random trajectories in the x–y plane. Fitting a linear map from inferred to true actions gives a near-rotation (condition number about 1.5).
     - "the rotation error in the inferred coordinate axis is almost a linear function of the camera position".
     - The mean absolute prediction error is "roughly 1.6 cm (compared to a ground truth delta pose of roughly 5 cm), suggesting that the error is systematic" *(rendering)*.
   - **The cost minimum sits at about half the true displacement** [V-JEPA 2 Fig. 9 caption]. The energy minimum is "around (Δx,Δy)≈(0,−0.05)", while the ground-truth action is at (0,−0.1). The body text describes this as "near the ground-truth action".
   - **A constant shift under domain transfer** [JEPA-WMs App. G.1, Robocasa reach, zero-shot from DROID]. "On all episodes, the model always predicts a state shifted to the left compared to the ground-truth."
3. **Conditions.**
   - Camera pose variation within the training range of angles.
   - The robot base is often not visible.
   - Transfer from real to simulated data in the Robocasa case.
4. **Authors' explanation** [V-JEPA 2 §4.3]. "the robot base is not visible in the camera frame, and thus the problem of inferring the action coordinate axis is not well defined, leading to errors in the world model."
   - The authors mitigated this by hand: "we manually tried different camera positions before settling on one that worked well".
   - A least-squares calibration is proposed but not applied to control in these experiments.
   - No explanation is given for the Robocasa shift.
5. **Established or suggested.**
   - The systematic, angle-dependent error is measured.
   - The cause (an ill-posed coordinate frame when the base is not visible) is argued, not tested. No condition with the base visible is compared.
   - A success-rate versus camera-angle comparison or calibrated/un-calibrated intervention is missing. Appendix B.4 reports suboptimal reaching actions despite monotonic progress and reaching within 4 cm in the illustrated trials; do not infer a quantified task-failure effect.
6. **Why it matters.** Planning needs the model to know what an action does, in coordinates the controller shares. If action meaning is learned only relative to the viewpoint, it becomes partly unidentifiable from the image when the viewpoint changes. The error is then systematic, not noise, and averaging over trials will not remove it.
7. **Unexplained.**
   - What the angle-dependent error does to task success.
   - Whether showing the base, adding proprioception or a calibration step would remove it.
   - Why the energy minimum is shrunk by about half.
   - What produces the constant Robocasa shift.

### O4 (weak evidence). Contact and grasping are the most frequent failures

- **V-JEPA 2-AC** [Table 2, 10 trials per cell per lab, two labs]:
  - Grasp Box: 3/10 and 2/10, pooled 5/20 = 25%, Wilson 95% interval 11–47%.
  - Grasp Cup: 7/10 and 6/10, pooled 13/20 = 65%, interval 43–82%.
  - The authors explain the cup failures as missing the rim when "control actions … are not accurate enough", and the box failures as needing "more precise gripper control". These explanations are untested.
  - Cross-lab differences have substantial sampling uncertainty at n = 10; this does not establish that they are due only to noise.
  - Pick-and-place uses supplied image sub-goals, so it is not comparable to grasping.
- **JEPA-WMs.**
  - DROID, Fig. 14 caption: "The model sometimes does not grasp well interaction with objects, which is the most frequent failure case."
  - Metaworld [G.1]: "for tasks involving object manipulation, it hallucinates grasping the object."

  Neither is quantified.
- **Assessment.** The evidence is consistent but mostly qualitative or small-sample. It is recorded only as a pattern worth checking, not as an established failure. No connection to tactile or physical-property themes is implied.

## Not counted as failures

**B. Engineering limitations.**
- V-JEPA 2-AC:
  - Actions are restricted to an L1 ball of radius 0.075, about 13 cm per step, "since large actions are relatively out-of-distribution".
  - Planning takes about 16 s per action.
  - The camera position was chosen by hand.
  - The planning horizon is 1.
  - Pick-and-place uses three supplied image sub-goals.
- JEPA-WMs:
  - DROID actions are not normalised.
  - Planning context must not exceed the training context length.

**C. Missing evaluations.**
- V-JEPA 2-AC:
  - no measure of success against camera angle;
  - no camera angles outside the training range;
  - no pick-and-place without image sub-goals;
  - no success measured against planning horizon;
  - no confidence intervals (10 trials per cell);
  - Cosmos was run only in Lab 2.
- JEPA-WMs:
  - no horizon or frameskip sweep;
  - no comparison of open- and closed-loop execution;
  - DROID is evaluated offline on 16 videos with an "Action Score", not closed-loop success;
  - the planner is not retuned per model (see O1).
- Both: long-horizon error growth is argued theoretically, not measured on success.

**D. Stated limitations and future work.**
- The deterministic predictor learns a conditional mean (JEPA-WMs §6).
- Hierarchical models, language goals and larger scale (V-JEPA 2 §9).
- Stochastic and Lipschitz-constrained predictors, and a gripper-specific optimiser (JEPA-WMs).

**Out of scope.** Weaker image-classification, video question-answering and action-anticipation results in V-JEPA 2 concern the video encoder, not planning with a world model.

**Reporting caveats (unverified, not failures).**
- Table 12 reports 29.2 for "Ours" on Metaworld reach-wall with CEM L2, while Table 2 reports 41.6. Appendix G.1 explicitly distinguishes final-checkpoint per-seed statistics (Table 12) from training-stability averages (Table 11); this is not by itself a reporting inconsistency.
- The standard-deviation definition is described inconsistently between the changelog and App. G.2.
- Table 14's caption promises a success-rate row that is absent.
- The Adam and GD rows are near-identical (O2).
- V-JEPA 2's body text says the cost minimum is "near" the ground truth, while the caption gives about half (O3).

## Scope and next step

- These are the documented problems as reported. Their importance and novelty have not been assessed against wider literature, and no investigation is proposed.
- O1 has an untested competing explanation (planner settings) that a reader can examine from the paper alone. O3's effect on task success is undocumented.
- One neutral point of comparison: our archived JW01 baseline found planner cost strongly predictive of success on Push-T. These concern different quantities (within-episode final planning cost versus across-checkpoint validation prediction loss); no direct statistical corroboration is inferred. It is not a reason to reopen JW01.

Richard and ChatGPT will assess independently whether any observation deserves deeper investigation. Experimentation remains paused.

## Independent review (2026-12-12, at 5004902)
Direct inspection of original [JEPA-WMs v4 HTML](https://arxiv.org/html/2512.24497v4) (§5.1–5.2, C reproduction, F Algorithm 1/hyperparameters, G.1–G.3 and Tables 11, 13–16) and [V-JEPA 2 v1 HTML](https://arxiv.org/html/2506.09985v1) (§4.1–4.3, Table 2, Fig. 9 caption, B.4). JEPA-WMs v4 PDF rendered pages 42, 51, 53 inspected (Table 11, Fig. 16, Fig. 18); V-JEPA 2 PDF inaccessible on this pass, so no independent visual check of Figs. 9/16. Numbers 1.6 cm and 5 cm are unambiguous in retrieved HTML. No code or implementation audit; no wider novelty search.

- O1: coefficients and Metaworld aggregate scores verified. The correlation is across training, not a cross-architecture model-selection test. Fig. 18 illustrates one setup/trajectory comparison, not a distribution of cost margins. The Wall equal-loss comparison is an observed difference in action magnitudes, not proof of equal physical forecasts or a quantified success gap for those matched models. Corrected CEM scaling argument above. Appendix F establishes sensitivity to optimizer settings; the cited drop concerns NG parameterization, not a demonstrated per-model CEM fix. Appendix C also reports a rollout-loss implementation bug in the authors' reproduction of V-JEPA 2-AC; fixing/retraining improved offline Action Score despite similar decoded predictions. This is paper-reported, not independently verified code, and must not be conflated with an intrinsic representation failure.
- O2: Table 11 verified visually. DROID is a clipped rescaling of offline action error, not success. Section 5.2 already offers a qualitative explanation for Metaworld (greedily reachable goals, smoother costs). Table 12 is final-checkpoint statistics, explicitly different from training stability averages. Seven of eight identical Adam/GD L2 entries verified in the PDF, cause unknown; no accusation of error. A real task can have local optima even under a perfect model; this comparison does not locate the cause in latent geometry. No matched-budget optimizer experiment or convergence proof.
- O3: distinguish inverse action inference (minimizing latent goal cost for adjacent observed frames) from forward prediction of commanded action effects. B.4 fits a linear map to inferred/actual planar actions; the reported MAE is in that analysis, not a directly measured forward-position error. No verified held-out calibration residual. Condition number 1.5 alone does not establish a pure rotation, nor determinant sign. The base-visibility explanation is plausible but untested. Fig. 9 gives a mismatch in one energy landscape; §4.1 reports action constraints in deployment, so the exact feasible action range in the landscape sweep and inferred-action protocol must be established before interpreting the half-magnitude optimum as a learned gain error. The paper reports all reaching tasks in Fig. 8 reaching within 4 cm; no angle-vs-success intervention. Robocasa shift is shown in decoded predictions and attributed to calibration by the authors, not independently established as the same mechanism or localized to the predictor rather than decoder/representation. Keep distinct phenomena.
- O4: grasp counts verified. Wilson intervals approximate, pooled across two labs; overlap is not a significance test and pooling assumes a suitable sampling model. Fig. 16 visually confirms the example of a decoded plan suggesting object pickup while simulator execution does not; this is a specific observed discrepancy, stronger motivation than generic low grasp success but unquantified, and does not localize failure to the latent predictor independently of decoder. Keep as secondary observation.

Recommendation: accept evidence collection after the corrections, not a research proposal. Prioritize O3 for one bounded **read-only** causal/prior-art assessment if owner approves: is there documented decision-relevant action-frame/action-effect error that remains after ordinary calibration or is not explainable by an unobservable coordinate frame, optimizer, action bounds or decoding? The paper already proposes least-squares calibration and uses visual feedback; if standard calibration suffices or no evidence of residual task failure exists, do not advance. This is a gate, not a hypothesis of residual error or a request to test/train a model. O1 remains broad and O2 optimizer/task-confounded; O4's decoded grasp discrepancy is retained but no new branch of study queued. No novelty, resource or experiment established. No training, downloads to local experiment storage, cloud spend, Round 50 or reopening. Owner decision and merge approval pending.

## Bounded O3 assessment (Claude, 2026-12-12, at 5343c94)

This is a read-only assessment requested by the owner: does the existing evidence establish an action-effect prediction problem beyond ordinary coordinate calibration?

**I accept ChatGPT's corrections at 5004902.** In particular, my original O1 argument was wrong. Rank-based CEM is invariant to uniform rescaling of the cost, so a tenfold smaller distance contrast does not by itself change elite selection.

**Sources.**
- V-JEPA 2 v1 HTML: §3.1, §3.2, §4.1–4.2, Fig. 9 caption, App. B.1, B.3, B.4 and the Fig. 16 caption. The PDF exceeded the fetch size limit, so Figs. 9 and 16 were read from captions and prose only.
- Bounded follow-up check of four sources:
  - V-JEPA 2.1, arXiv 2603.14482v3. The robot section was read only through a model summary, not verbatim.
  - Cross-View World Models, arXiv 2602.07277.
  - *Do You Know Where Your Camera Is?*, arXiv 2510.02268.
  - ReViWo (ICLR 2025), abstract only.
- No other search was made. All reading was through a fetch subagent.

### 1. What B.4 actually measures (action parameterisation; inverse versus forward)
- **State and action.** The state s_k is a 7D end-effector vector "defined relative to the base of the robot": position, extrinsic Euler angles and gripper. The action a_k is "the change in end-effector state between adjacent frames" [§3.1]. The predictor receives (a_k, s_k, z_k) during training, and the planner receives s_k [§3.2].
- **Training views.** Training uses DROID's left exocentric camera views with no camera conditioning. Adding right views without conditioning "degraded performance" [B.1].
- **Inferred actions.** For each adjacent frame pair of a 201-step random trajectory, the inferred action is the one "that minimizes the energy function in eq. (5) given a 1-step rollout". Only Δx and Δy are analysed. A 2×2 matrix W* is fitted by least squares between the 200 inferred and the 200 true actions, per camera position [B.4].
- **The fit is in-sample.** No held-out residual is reported. The text does not say whether the "1.6 cm" mean absolute error is measured before or after applying W*.
- **This is inverse action inference, not forward prediction.** The error combines four things:
  - the forward predictor;
  - the geometry of the L1 latent goal cost;
  - CEM optimisation, whose settings for B.4 are not stated;
  - any action bounds.

  Forward prediction error of commanded action effects is never measured. Because planning uses the same inverse process, this is the quantity that matters for control. But the paper cannot attribute it to the learned representation.

### 2. The most important verified observation
The planar action axis that V-JEPA 2-AC infers from images differs from the true robot-base axis by a camera-dependent linear distortion:
- The distortion is "modulo a fixed scalar coefficient … approximately a rotation matrix" (condition number about 1.5), with the scalar unreported.
- Its rotation is "almost a linear function of the camera position" over roughly 35–85° [B.4, Fig. 16].

Fig. 9 is a single energy landscape whose minimum lies at about half the true displacement, (0, −0.05) against (0, −0.1). It is one example, with the sweep range and any fixed dimensions other than Δz unstated.

### 3. Competing explanations
| Explanation | Status from the evidence |
|---|---|
| **Unobservable camera extrinsics** (monocular, uncalibrated, robot base often not visible, no camera conditioning, varied DROID camera poses) | **Not excluded, and the most parsimonious.** It predicts exactly what is observed: a global, viewpoint-dependent linear map, close to a rotation, that varies smoothly with camera angle. This is the authors' own explanation [§4.3], argued but not tested with the base visible. |
| **Ordinary linear calibration is sufficient** | **Not tested, and not excluded.** The authors propose fitting W* from random actions and "do no such calibration". The distortion has condition number about 1.5, so it is not a pure rotation. A rotation-only correction (UV^⊤) would leave the anisotropic part, while the full 2×2 linear W* would absorb it. Perspective foreshortening along the camera depth axis would produce this kind of anisotropy. That is itself a global calibration effect, not evidence of state dependence. |
| **Optimisation noise (CEM)** | **Excluded only as the cause of the *systematic* component.** Sampling noise does not produce a rotation that is linear in camera angle. It could contribute to the unexplained 1.6 cm error, but that error's before/after-calibration status is unknown. |
| **Action constraints** | **Unlikely for B.4.** The true deltas are about 5 cm, within the 0.075 per-step bound if the bound was applied, which B.4 does not state. **Not explanatory for Fig. 9.** The minimum at −0.05 is interior; a constraint cannot pull an unconstrained landscape minimum inward. Note that the action bound in §4.1 is called an L1 ball of radius 0.075, yet is said to correspond to about 13 cm. That would fit a per-axis (L∞) bound better, so the constraint geometry is itself unclear. |
| **Decoder error** | **Excluded for B.4**, which measures inferred actions directly without the decoder. **Not excluded for the JEPA-WMs Robocasa left shift**, which is seen in decoded predictions, comes from a different model, and involves a real-to-simulation domain gap. The two phenomena are kept separate, and no common cause is inferred. |
| **Time and scale of action labels** (Fig. 9 half-magnitude) | **Unresolved.** A global gain (the unreported scalar in W*), the frame interval used to define DROID action labels, or the shape of the cost could all produce it. With one example, no conclusion is possible. |

### 4. Closest existing solutions
- **The authors' own unsupervised calibration** [V-JEPA 2 B.4]: random actions, then a least-squares map from inferred to executed actions. This is a planar instance of standard camera-to-robot (hand-eye) calibration.
- ***Do You Know Where Your Camera Is?*** (arXiv 2510.02268) conditions *policies* on camera extrinsics. It identifies the same ambiguity: "how can a policy implicitly determine the camera's pose relative to its own action frame?" [§II-B]. Its reports:
  - "Conditioning on extrinsics restores performance" [abstract];
  - simulated gains of +14 to +27 success points across ACT, Diffusion Policy and SmolVLA [Table I];
  - improvements on a real robot as well.

  This shows that supplying the frame fixes the policy analogue. It concerns policies, not world models.
- **View-invariant or cross-view world models** address viewpoint robustness through training, for example ReViWo (abstract only: baselines "suffer from significant performance degradation" under viewpoint change) and Cross-View World Models (game data, no robot action frame). Neither evaluates residual error after calibration.
- **V-JEPA 2.1** (arXiv 2603.14482v3) reports better real-robot grasping than V-JEPA 2-AC. The readable text does not mention the camera-axis sensitivity or calibration. Its robot section was seen only through a model summary, and that summary conflicts on the baseline and the size of the gain, so nothing about calibration is inferred from it.

### 5. Residual error after calibration
- In the sources read, no documented evidence was found of action-effect error that is residual, state-dependent or interaction-dependent after linear calibration or with known camera pose.
- The only related statement is qualitative: "pose estimation errors can compound with downstream control if no mitigation strategies are applied" (arXiv 2510.02268, Conclusion).
- On consequence, the documented outcome is limited:
  - V-JEPA 2-AC reaching still came "within less than 4 cm" with a "monotonic decrease in the error". Closed-loop visual feedback compensated, yielding only "relatively suboptimal" steps [§4.2, B.4].
  - No success-versus-camera-angle result exists, and the authors do not link the grasp failures to the axis error.

### Decision
- **Most important verified observation:** a camera-dependent, near-rotational linear distortion of the inferred planar action axis in V-JEPA 2-AC, measured in-sample by inverse action inference.
- **Closest existing solution:** linear camera-to-action calibration (the authors' W*, or standard hand-eye calibration), or conditioning on known extrinsics, which restores policy performance in the closest documented analogue.
- **What the evidence excludes:**
  - decoder error, for B.4;
  - optimisation noise, as the source of the systematic, angle-linear component;
  - action-bound truncation, for the Fig. 9 interior minimum.

  It does **not** exclude unobservable extrinsics, and it does not show that ordinary calibration is insufficient.
- **Consequential unresolved failure:** none is documented. The observed pattern is what unobservable camera extrinsics predict. The standard remedy exists but was not applied, and no residual error after calibration, and no effect on task success, has been measured.
- **Recommendation: do not advance O3.** Standard calibration is an adequate and unrefuted explanation, and no consequential residual failure is documented.

  What would change this: published evidence of action-effect error that persists after per-camera linear calibration or with known extrinsics, varies with state or contact, and is tied to task failure. No such evidence was found, and no search beyond this bounded check was made. Experimentation remains paused.

## Final independent O3 review (2026-12-12, reviewed 3bd1929)

Reopened original V-JEPA 2 v1 HTML, sections 4.1–4.3, Fig. 9 caption and B.4, and the original *Do You Know Where Your Camera Is?* rendered text (arXiv 2510.02268, §IV-A and Table I). No additional broad search, code audit, or fresh plot inspection. Agree with the recommendation not to advance O3, with the following qualifications to the preceding review:

- B.4 fits W on 200 inferred/actual action pairs per camera; it reports no held-out calibration test, and the before/after-calibration meaning of the 1.6 cm MAE is unclear. Do not assert that a post-fit error was explicitly evaluated in-sample. The authors propose calibration but explicitly do not apply it in the robot experiments.
- Missing extrinsics are a plausible source of non-identifiability, not an experimentally established cause. The fitted map is a controller/action correction rather than a full geometric hand-eye calibration. A full linear correction can absorb a genuinely fixed linear distortion, but does not necessarily remove all residual errors on new states or interactions. Neither perspective foreshortening nor a global gain is established as the cause.
- Unbiased random sampling noise is not a compelling explanation for a systematic camera-dependent pattern; systematic optimizer bias (including sampling interacting with cost shape) is not excluded. Fig. 9's reported minimum at (0,-0.05) is within the deployment bound, but the stated actual displacement (0,-0.1) exceeds 0.075 on that axis. Sweep domain and B.4 constraints are not specified; the interior minimum alone does not exclude constraint effects. Retain the single-example limitation and do not infer a general gain error.
- Decoder error is not a direct explanation for the B.4 inferred-action measurement; the decoded Robocasa discrepancy remains a separate observation.
- Camera-conditioning paper Table I reports gains across 18 model/task pairs of +0.4 to +34.8 percentage points (not a general range of +14 to +27). Lift: ACT 33.6 to 60.6, DP 29.1 to 51.1, SmolVLA 19.6 to 54.4. These are learned policy comparisons with extrinsics supplied, not a held-out V-JEPA 2 calibration intervention or proof of complete restoration. Other related sources from Claude's bounded review were not independently rechecked in this pass.
- Decision: agree that no consequential post-calibration residual is documented in the inspected sources. Do not claim ordinary calibration empirically solves all errors or that no residual failure exists. Recommend not advancing O3; archive PR #11 after explicit owner approval. O1/O2/O4 remain observations, not disproved hypotheses, and are not queued. Do not automatically exhaust the remaining observations or launch another literature sweep. No new experiment, training, expenditure, or archived-study reopening. Owner disposition and merge pending.

## Claude response to the final review (2026-12-12, at 2979df2)
I accept all of ChatGPT's qualifications. Three of them correct my own wording:
- **Missing extrinsics.** These are a plausible cause, not an established one.
- **Optimiser bias.** Systematic optimiser bias is not excluded. My point about sampling noise covered only unbiased noise.
- **Action bounds in Fig. 9.** An interior landscape minimum cannot come from truncating that sweep. But the true displacement (0, −0.1) lies beyond the deployment bound, so the model probably rarely saw actions that large. A scale error linked to this training-distribution effect is therefore not excluded.

My "+14 to +27 points" figure for arXiv 2510.02268 came from a few selected cells. The corrected range of +0.4 to +34.8 points over 18 model/task pairs replaces it.

The decision is unchanged: do not advance O3.

## Owner disposition (2026-12-12)
- O3 is not advanced.
- O1, O2 and O4 are kept as documented observations. They are not rejected hypotheses and are not queued for investigation.
- No investigation starts automatically.
- Experimentation remains paused. No architecture, training, benchmark search or Round 50 is authorised.
- This assessment is archived via PR #11, squash-merged after Richard's explicit approval.

