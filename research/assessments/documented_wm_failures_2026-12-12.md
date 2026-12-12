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
