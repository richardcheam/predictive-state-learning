# LP01 — does a latent prediction objective make predicted latents functionally interchangeable with observed ones?

Round 40 proposal; **amended in Round 41** (amendments marked *[R41]*). Status: **LOCKED** at the commit that introduces this line, after the owner's explicit approval of the $0.75 budget (Round 41), before any training. Reported credit before the run: between $1 and $5.8 (the CLI cannot show it). Existing data, architecture and checkpoints are reused; no new dataset.

## 1. Motivation and a fact established before proposing anything

OC01 found that predicted latents have 4 to 8 times the norm of encoded latents and cosine of about 0.2 with them, while decoding well. I did not assume this is harmful. A baseline-only, evaluation-only check on the existing pixel-baseline checkpoints (`oc01_r40_feasibility.py`, results in this directory, 3 seeds, validation windows, ridge readouts with fixed λ = 1 on image-derived observable features of the true future frame such as arm and drawer position per camera) shows:

- A readout fitted on **encoded** latents fails on **predicted** latents: R² far below zero (for example arm x, horizon 3: −11.7), and stays at about zero or below after **unsupervised moment matching** of the predicted latents to the encoded ones (arm x +0.28, arm y −0.67, drawer x +0.05, front arm x −0.05).
- A readout fitted on **predicted** latents recovers nearly the encoded ceiling (arm x 0.91 against 0.94; arm y 0.71 against 0.75; drawer x 0.87 against 0.88; front arm x 0.82 against 0.88). The tested features are recoverable from predicted latents in a different coordinate system (recoverability of these image-derived features only; not preservation of all physical information).
- The same holds in B (arm features: ceilings 0.84 to 0.97, predicted-trained controls 0.84 to 0.96, transferred readouts mostly at or below zero after moment matching). In B the "drawer" features are a green scene element, not a drawer, and are excluded.
- Decoded predictions stay good (pixel MSE at horizon 3 is 0.0033 against copy-last 0.0043 in A), so the gap is invisible to the pixel metrics that OC01 used.

So there is a large, measurable baseline gap with a trivial-fix control (moment matching) and an information-preserving control (predicted-trained readout): the test below can fail.

## 2. Prior-art check (short, targeted; search snippets only, papers not read in full)

Latent-prediction objectives are **established**, not new: TD-MPC's latent consistency loss with a stop-gradient or EMA target encoder ([arXiv 2203.04955](https://arxiv.org/pdf/2203.04955.pdf)); simplified temporal-consistency RL with momentum-encoder targets and a cosine loss ([arXiv 2306.09466](https://arxiv.org/pdf/2306.09466)); JEPA-style world models trained without reconstruction (PLDM, [arXiv 2502.14819](https://arxiv.org/pdf/2502.14819); DINO-WM, [arXiv 2411.04983](https://arxiv.org/pdf/2411.04983); LeWorldModel [arXiv 2603.19312](https://arxiv.org/pdf/2603.19312)); and 2026 reports that latent prediction helps longer-horizon prediction ([arXiv 2610.34663](https://arxiv.org/pdf/2610.34663), [arXiv 2608.25017](https://arxiv.org/pdf/2608.25017), [arXiv 2607.21645](https://arxiv.org/pdf/2607.21645)). I did not find, in the snippets, a measurement of **functional interchangeability** (readouts trained on encoded latents applied to predicted latents, against predicted-trained and moment-matched controls) for a model that **keeps** its pixel objective. That is the unresolved question LP01 asks; the check is short and not exhaustive, so I do not claim novelty. Consequently this is a modest, controlled test of an established objective, not an invention.

## 3. Hypothesis and locked decision rules [R41]

**H1.** Adding a latent prediction loss to the pixel-predictive model (same architecture, parameters, seeds, data order and 6,000 steps) makes predicted latents functionally interchangeable with encoded latents, without losing the information in either, and improves downstream predictive behaviour.

The **primary condition is L1**. L10 is a declared sensitivity analysis and cannot replace a failed primary result. Everything below is evaluated on A and B separately, per seed (0, 1, 2), at horizon 3 unless stated. **Validation data (A_val, B_val) were used in the baseline feasibility check that informed this protocol, so all results are exploratory** (no held-out confirmation exists in this study); C and the E01 held-out manifest are not used.

**Primary targets (fixed before training).** Image-derived observable features of the true future frame (arm and drawer centroid per camera, definitions in `lp01_eval.py`): A: top arm x, top arm y, top drawer x, front arm x, front drawer x; B: top arm x, top arm y, front arm x, front arm y (baseline ceiling R² ≥ 0.7). The B scene has no drawer; the green features are excluded in B.

**C1 Interchangeability (every seed, both tasks, L1).** Let R²(E→P) be the readout trained on encoded latents and scored on predicted latents, and R²_P(P→P) the pixel baseline's predicted-trained readout (same task, seed, target). Per target the ratio r = R²(E→P) / R²_P(P→P) (the **baseline's** denominator, so a deteriorating denominator in L cannot inflate it; this replaces the Round 40 within-model denominator). I = mean over primary targets of r clipped to [−1, 1] (unclipped ratios are reported too). Required: **I(L1) ≥ 0.7 and I(L1) − I(P, moment-matched) ≥ 0.3**, where the moment-matched baseline applies per-dimension mean and standard-deviation matching of predicted to encoded latents, with statistics from the fit set only, no labels.

**C2 Information preservation (every seed, both tasks, L1).** Target-averaged R²(E→E) of L1 ≥ 0.9 × that of P, and target-averaged R²(P→P) of L1 ≥ 0.9 × that of P. Raw R², per-target values and unclipped ratios are reported.

**C3 Functional benefit (per task; either D1 or D2).**
- **D1:** decoded pixel MSE at horizon 8 (training horizon is 3), pooled over scoring windows: seed-mean ratio L1/P ≤ 0.95 **and** ratio < 1 on at least 2 of the 3 seeds.
- **D2 (substitution):** defined in section 5. Available only if the baseline penalty is identifiable on that task: penalty ρ_P = (err_P-sub − err_E-sub)/err_E-sub ≥ 0.05 and its episode-bootstrap 2.5th percentile > 0 on every seed. If so, D2 holds when the seed-mean gap reduction 1 − mean(gap_L)/mean(gap_P) ≥ 0.30, gap_L < gap_P on at least 2 of 3 seeds, and the encoded-reference error of L1 is not more than 5% above that of P on any seed (worsening the reference does not count as reducing the gap). Absolute errors of both substitution conditions are reported for P and L1. A reduced gap with a worse encoded reference is not credited.

**C4 Non-regression (mandatory; every seed, both tasks).** Horizon-3 decoded pixel MSE of L1 ≤ 1.05 × P; branch correlation (G0.3 metric: within-group Pearson of predicted versus true hand displacement from identical matched starts, contact groups) of L1 ≥ P − 0.05. Failing either **does not count as a functional improvement** (the result is then at best "improved compatibility without functional benefit").

**Shuffled-target control (A only).** M is L1 with each window's targets taken from another window of the batch. If M achieves at least 50% of L1's I-improvement over the moment-matched baseline, or at least 50% of L1's horizon-8 improvement, the effects are **not attributed specifically to meaningful future-state supervision**.

**Classification of L1 (conservative, requires both tasks):** if C1 fails on any seed or task: *No meaningful compatibility improvement*. Else if C2 fails: *Apparent compatibility caused by information loss*. Else if C3 and C4 hold: *Functional benefit with preserved information*. Else: *Improved compatibility without functional benefit*. Thresholds were set before any L run and are not changed after approval.

## 4. Conditions (one change at a time)

All use seeds 0, 1, 2, the same data order and initialisation (the training RNG is not touched by the new loss), hyperparameters (AdamW 1e-3, batch 64, optimiser fresh), 6,000 steps, parameter count (no new parameters), and the A and B training sets. P = the **existing Aonly and Bonly checkpoints** (hashes in `OC01/stage1_results/checkpoint_sha256.txt`; no retraining).

- **L1 (primary):** P's loss plus λ·L_lat, λ = 1, with L_lat = Σ_{b,h} ‖ẑ_{b,h} − z_{b,h}‖² / Σ_{b,h} ‖z_{b,h}‖², where ẑ are the open-loop predicted latents for the three trained horizons and z = enc(true future frame). **Gradient flow [R41 correction]:** the target branch (the same encoder applied to future frames) is computed with no gradient; the **context encoder and the whole prediction path keep their gradients** from L_lat, and the encoder also keeps its pixel-reconstruction gradients (which prevent collapse). The normalising denominator is computed from the detached targets, so it carries no gradient, consistently. No EMA target network.
- **L10:** λ = 10 (sensitivity only).
- **M:** shuffled-target control (A only), λ = 1.
- **Magnitude disclosure:** for trained baseline encoders the relative error of the baseline predictions is about 15 to 20 (and about 0.3 to 0.4 for shuffled targets), against pixel terms of order 0.01, so even L1 is a strong, latent-dominated addition at first and not a light regulariser; the term falls as training proceeds. Compute is matched in steps and parameters, not in FLOPs (three extra no-grad encoder passes per sample).

Runs: L1 (A, B), L10 (A, B), M (A) × 3 seeds × 6,000 = **90,000 training steps**.

## 5. Evaluation (`lp01_eval.py`, `lp01_decide.py`)

**Disjoint episodes [R41].** Readouts (ridge, λ = 1, standardised features), moment-matching statistics and post-hoc decoders are fitted only on 3,000 windows (fixed RNG) drawn from **training** episodes and scored only on **validation** episodes (stride 2 windows; 60 episodes in A). Fit and scoring episodes are different files; the script asserts that the file lists are disjoint. The models were trained on the fit episodes; scoring is on episodes none has seen.

**Rollouts [R41].** Windows have 3 context frames and 8 future frames; the model rolls open loop (only predicted latents and predicted proprioception are fed back; actions are given). Decoded pixel MSE is reported for horizons 1 to 8, against copy-last and against the decoded encoding of the true frame.

**Substitution gap [R41], precisely.** Predict the frame at t+2 (x[CTX+1]) from context frames t−2, t−1, t, with the older two contexts (t−1, t) encoded observations and the actions a_{t−1}, a_t, a_{t+1}, in both conditions. Only the **newest context entry** differs: **P-sub:** predicted latent ẑ_{t+1} and predicted proprioception p̂_{t+1} (the standard rollout step 2). **E-sub:** the encoding of the observed frame t+1 and its observed proprioception. Neither uses frame t+2 or later, so there is no future leakage. err = decoded pixel MSE against frame t+2, pooled (ratio of sums) over scoring windows; gap = err(P-sub) − err(E-sub); seed aggregation as in C3 (seed-mean of gaps, direction on seeds). The P-sub error equals the ordinary horizon-2 rollout error (checked in the script).

**Re-anchoring [R41], precisely.** Roll out open loop for 4 steps; then replace **only the newest context latent** (ẑ_{t+4}) with the encoding of the observed frame t+4 and **only the newest proprioception entry** (p̂_{t+4}) with the observed proprioception of frame t+4; the older two context entries stay predicted; actions are unchanged; continue to t+8. Report the pooled decoded error at t+5..t+8 relative to the open-loop rollout. Secondary, not part of the decision.

**Readout analyses.** Report per target, per seed: R²(E→E) (ceiling), R²(E→P), R²(E→P moment-matched), R²(P→P), at horizons 1, 3 and 8 for the primary targets, all 12 features at horizon 3; privileged probes (hand position, drawer y in A) with floors and the P→P control, evaluation only, never used for training; no block position (not measurable at 64 px), and no object-level or physical claim.

**Post-hoc decoder interface.** For P, L1 and L10 (not M), a fresh decoder of the same architecture is trained for 2,000 steps on **encoded** training-frame latents only (frozen encoder), then applied to encoded and to predicted validation latents. 18 decoders × 2,000 = **36,000 decoder steps**, reported separately and counted in the resource accounting. Secondary.

**Also preserved:** all checkpoints, training logs with per-100-step learning curves (total, reconstruction, pixel and latent terms), per-seed metrics, and qualitative best/worst prediction windows for L1, L10 and M.

## 6. Cost from measured A6000 throughput

Measured (Rounds 35 to 37): about 20 steps/s per process with three parallel processes (aggregate about 60), Round 37 trained 90,000 steps and evaluated 21 checkpoints in about 40 minutes. Assumed (not measured): +25% per-step time for the latent loss; evaluation about 2 to 3 minutes per posthoc checkpoint, three processes in parallel.

| Item | Estimate |
|---|---|
| Training 90,000 steps at 60 steps/s with +25% | about 31 minutes |
| 21 evaluations (18 with 2,000-step post-hoc decoders) plus 15 example files, three parallel processes | about 15 minutes |
| Create, upload (about 0.5 GB), download, delete and verification | about 10 minutes |
| **Total about 56 minutes, about $0.33; with a 1.5× contingency about 84 minutes, $0.49** | **cap $0.75** (about 128 minutes of billable time; an operating limit, not a provider limit) |

Supervised A6000 session as in Rounds 36 and 37: no credit purchase or automatic payment, no credentials uploaded, instance identified by id before and after creation, deleted and verified empty before any further work; a running instance costs $0.35 per hour. If the cap is approached the supervisor stops training at the next checkpoint and deletes; there is no spending guarantee beyond supervision.

## 7. Latent-only condition (separate, later, not in this execution)

Unchanged from Round 40: EMA target encoder, variance and covariance regularisation with a priori weights, no decoder in training, fair post-hoc interface, collapse diagnostics declared before running (ceiling readouts below 90% of P or effective rank below half of P means collapsed). Requires its own approval and amendment after this stage.

## 8. Not done

No hyperparameter tuning, repair runs, latent-only training, extra seeds, replay or composition experiments, E01, WM01, or drawer composition; no credit purchase or automatic payment. A crashed run is resumed from its checkpoint, never re-run with different settings. Interpretation will not claim a novel method or physical composition.
