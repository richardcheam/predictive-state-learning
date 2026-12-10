# Round 22: design audit and proposed neural experimental design (nothing here is implemented, trained or authorised)

Stage 1, 1b and 1c are closed as failed feasibility experiments; all of their findings are preserved. Round 22 is a CPU-only audit by exact enumeration on development data (52 units: 44 train, 8 validation; 1,040 configurations, 218 candidates, horizon 10, 5 distractor states). No neural training, no new simulation (cached Stage 1 rollouts), no generator change, no held-out access (the 12 held-out units are not enumerated; verified by assertion). Code `e01/design_audit.py`; results `experiments/E01/m2/design_audit/design_audit_results.json`; resources: 8.2 s of host CPU, no GPU, no paid compute (`design_audit/ledger.jsonl`, `resource_accounting_round22.json`).

## Terminology correction

The "class-limited ceiling" of Stage 1c (recovery -0.82; results keys `class_limited_ceiling_*`) is the value of the best **class-keyed lookup readout over training classes**: a limit of that classifier's output space. It is not a universal upper bound on achievable utility. The achievable utility on the same validation rows is given by the factor and history oracles below (recovery 1.0 on rows whose factors are revealed). The wording is corrected in the readiness document, NEXT.md and the decision log; the results file keeps its original key names.

## 1. Can the instrument test compositional memory?

**Coverage (development data).**
- By construction of the split, the independence unit is (layout, za, zb). A validation unit's joint class therefore never occurs in training: 0 units in common, and for the revealed scripts (four of the five exploration scripts reveal both key colours; the "none" script reveals neither) 100% of validation rows belong to a joint class absent from training. **A joint-class classifier cannot, even in principle, be right on those rows. This is structural, not a training failure.** The 20% of rows in seen classes are exactly the "none" script rows, which need no key memory.
- Individual colours are covered. For every validation unit, its za colour and its zb colour occur in training **for the same layout** (1.0), and every colour occurs at both positions in each layout. Training has 10 to 12 of the 16 possible (za, zb) pairs per layout; no validation pair is seen.
- Possible: per-factor colour memory and readout, compositional recombination of seen colours in a seen layout, cross-script transfer. Structurally prevented: classification of unseen joint (layout, za, zb) combinations as classes; any lookup table keyed on the history (80% of validation history keys are unseen: history-keyed table value 0.3625 on validation). Not examined: layout generalisation (all four layouts are in training) and the held-out units.
- Perception is not the bottleneck candidate to blame: E0 found only four distinct carried-key images and four front-cell key images, all present in training.

**Exact factor-based oracle.** Information available in the observation history is the (layout, script, revealed key colours) tuple. The factor-oracle decision value equals the history-oracle value exactly on both supports (train 0.5409, validation 0.575); the history partition refines the factor partition only by the tile colours (718 against 180 groups on train), which do not affect any decision of the six observation-measurable objectives. So **factor memory carries all decision-relevant information.**

**Compositional readout.** The carried colour of a (script, candidate) pair is determined by one of three rules: none, za or zb. In training, 4,300 of the 4,360 pairs follow "none", 30 follow "za" and 30 follow "zb"; no pair is ambiguous, and the rule fitted on training reproduces all 34,880 validation carried colours exactly. A factor-wise readout built from this rule (perfect factor decoding assumed, uniform prior on unrevealed colours) reaches value 0.5833 on the revealed validation rows, **equal to the exact history oracle and a memory-value recovery of 1.0 (current observation 0.4583)**. So the required decision performance is achievable on unseen combinations, provided the remembered factors are available. On the unrevealed rows, the readout (0.375) is far below the validation-only history oracle (0.5417); that oracle is a support-dependent artefact (it knows the eight validation units' own colours) and is not an attainable target.

**Controls on the validation rows (train-fit readouts).** Action-only table 0.3125; current-observation table 0.375 (0 unseen keys); history-keyed table 0.3625 (80% unseen keys, fallback); state-free 0.4583 on the validation support itself (0.4015 train). Exact values on the own supports: action-only 0.4167 (train) and 0.5417 (validation); current observation 0.4015 and 0.4583. (Validation-own-support numbers share the support-dependence caveat; the train-fit rows are the generalisation comparison.)

**Verdict on question 1.** The instrument can test per-factor memory retention and compositional recombination on the existing split, with a factor-wise readout. It cannot test joint-class classification of unseen combinations. The earlier B11 supervision (a joint class head) was structurally unable to show generalisation; factor-wise supervision is the appropriate diagnostic.

## 2. Does B10's actual objective reward memory?

Exact floors (normalised cross-entropy, uniform weights over carry, front key, front floor and distractor symbol, candidates uniform, steps uniform), training support (the validation support in the JSON gives the same pattern; the total world-memory benefit is 0.0265 on both):

| predictor | carry | front key | front floor | distractor | overall |
|---|---|---|---|---|---|
| state-free (per candidate and step marginal) | 0.00286 | 0.00183 | 0.1062 | 0.4555 | 0.1416 |
| current observation (current frame including the symbol) | 0.00286 | 0.00183 | 0.1062 | 0.0 | 0.0277 |
| world history only | 0.00031 | 0.00023 | 0.0043 | 0.4555 | 0.1151 |
| full history | 0.00031 | 0.00023 | 0.0043 | 0.0 | 0.0012 |

- **The distractor target is solved by perception, not memory.** The five distractor states produce only two distinct symbol sequences (D_dist = 1 bit) and the symbol in the current frame determines the future ones: a current-observation predictor reaches 0.0. The distractor accounts for 80% of the state-free loss (0.1139 of 0.1416 loss units), and **needs no memory**. It does need that one bit to be in the final code, so it uses persistent capacity at the last step, but it does not reward retention.
- **Memory is rewarded in the world targets, mostly the wrong ones.** The loss reduction from history over the current frame is 0.0265 loss units (train; 0.0265 on validation). Of that, **tile (floor) colour memory is 0.0255 (96%) and key-colour memory (carry plus front-key targets) is 0.0010 (3.9%)**, i.e. 0.7% of the state-free loss. The tile colours are irrelevant to every decision utility. On validation the key-colour part is 0.0008.
- **Decision-relevant slice.** The final-step carried-item loss, which the downstream readout uses, is 0.0183 state-free against 0.0023 with history (train): the memory signal is real but small and sits inside a loss dominated by two other things.
- **Capacity competition.** The exact count of distinct predictive distributions for B10's features is 190 classes on training (7.57 bits) and 46 on validation (5.52 bits), plus 1 bit for the distractor: at most 8.57 bits (train) and 6.52 bits (validation) in all. **B10 at 10 bits does not bind** on the training support; a competition regime would start below about 8.6 bits (support-dependent). Within any binding budget, a predictive learner is rewarded 25 times more for remembering tile colours than key colours. So the actual target definition creates competition between memory of a decision-irrelevant factor and the decision-relevant one, in the direction opposite to the one a test of key-memory preference needs. The M1 bounds (B_bind 6 to 9, B_free 10 for the full-observation predictive machine and decision classes) are not assumed to transfer; the B10-specific counts above are the ones that apply.

## 3. Proposed minimal design (to be approved before any implementation; not implemented)

**Principle.** Test one capability at a time, and make every claim about capacity apply to a model whose only persistent information is a quantised code. Stage 1 to 1c entangled five things in one end-to-end training run (frame encoder with 465k parameters, recurrent gating, quantisation, joint-class supervision, a predictive target dominated by perception), so a failure could not be attributed.

| step | question | design | success criterion (declared before running) |
|---|---|---|---|
| N0 perception | can the frame be read? | frame to percept head (layout, carried colour, front-key colour, floor colour, distractor symbol), privileged supervision from the simulator, separate from every memory model; also a **symbolic-percept control** (exact one-hot percepts) so that all later steps can bypass the encoder | per-factor validation accuracy at or above the E0 criteria; reported separately |
| N1 retention | can a B-bit code retain a revealed factor? | a transition network on percept and action sequences with a persistent code only; factor-wise heads (za, zb, masked where not revealed) | validation accuracy above the train-majority baseline and at the exact-oracle value; mutual information code to factor |
| N2 composition | does it recombine seen colours in unseen pairs? | the existing split already provides it (every colour seen per layout, no pair seen); factor-wise readout through the fitted selector rule | recovery of the memory value at least 90% on revealed rows (the oracle readout reaches 1.0); "none" script rows must return the prior (negative control) |
| N3 prediction | does predictive learning produce the same memory? | only after N1 and N2 pass: B10-type targets, with the per-target losses and the final-step carry slice reported, the trained constant-state head and state ablations kept, and a code-to-factor probe | beat the constant-state head and ablations on the key-colour targets and slice; a change of the target set or weighting needs separate approval |
| N4 capacity | what happens when the budget binds? | bit sweep only after N1 to N3; budgets chosen from the exact counts: factor retention alone needs about 4 bits (two 4-colour keys); the B10 predictive state needs at most 8.6 bits on training | accuracy against bits, with the unquantised control labelled as not a bit-budget model |

**The recurrent transition network with computational width independent of the memory budget.** The persistent state is only m_t = FSQ_B(f(m_{t-1}, x_t, a_t)), where m_t has d_m dimensions and L levels (B = d_m log2 L), and f is a wide feed-forward network (for example two hidden layers of 256 units) evaluated afresh at every step. Its hidden activations are never carried. Width W and the memory budget B are therefore set independently; the 128-d encoder embedding and any GRU hidden state of the earlier stages disappear from the persistent state. Conventions to keep all persistent information inside the code:
1. no carried hidden activations, gates or cell states beyond m_t (a deterministic GRU state next to discrete latents, as in the RSSM of PlaNet and DreamerV2, would carry unbounded extra information and is the case to avoid);
2. layer normalisation without running statistics, no batch statistics across time, no dropout masks shared across steps;
3. an externally supplied deterministic clock t is allowed (it carries no information about the hidden factors) and is declared;
4. heads see the code and, for predictive heads, the candidate sequence only; no skip connection from perception to a head;
5. the code-only replay check, the bin-perturbation check and the CPU/device consistency check are retained, and a new check recomputes every step of a sequence from the stored codes and inputs alone, to show the transition has no hidden state;
6. quantisation applied at every step with the straight-through estimator, hard rounding at evaluation.

**Optimisation hygiene (recorded as hypotheses, not as established causes).** The observed failures were saturated recurrent units and vanishing gradients with input pre-activations growing from about 2 to 5.5 within 50 updates, while the GRU default initialisation bound is set by the hidden size, not by the fan-in of 137. The proposal therefore uses fan-in-scaled initialisation in the transition network and monitors pre-activation scale, saturation and per-module gradient norms, but does not claim that initialisation is the cause (that was not tested). The B10-only collapse without quantisation and the B11 survival without it are unexplained.

**Why this design.** Each step has a criterion that can fail for one reason. The factor-wise heads remove the structural impossibility of joint-class generalisation. The percept bypass removes the encoder from the memory question. The wide stateless transition separates computation from memory, so a capacity sweep varies only the code. The predictive step is deferred because the audit shows the existing B10 target mostly rewards perceiving the current distractor symbol and remembering irrelevant tile colours.

**Literature (cited from memory; not re-verified in this session, check before relying on exact claims).**
- Gradient pathologies and gating in recurrent networks: Pascanu, Mikolov and Bengio (2013); Hochreiter and Schmidhuber (1997); Gers, Schmidhuber and Cummins (2000); Cho et al. (2014); Jozefowicz, Zaremba and Sutskever (2015) on forget-gate bias.
- Recurrent capacity and trainability: Collins, Sohl-Dickstein and Sussillo (2017), which reports a limited number of bits per parameter and trainability limits at small sizes.
- Initialisation: Glorot and Bengio (2010); He et al. (2015); Saxe, McClelland and Ganguli (2014); Le, Jaitly and Hinton (2015).
- Discrete bottlenecks: Bengio, Leonard and Courville (2013) for the straight-through estimator; van den Oord et al. (2017); Mentzer et al. (2023) for finite scalar quantisation.
- Predictive state: Littman, Sutton and Singh (2001); Downey et al. (2017) on predictive state recurrent networks.
- Compositional evaluation and factor supervision: Lake and Baroni (2018); Keysers et al. (2020) on compound divergence; Locatello et al. (2019) on the need for inductive bias or supervision for factor recovery.
- Information bottleneck: Tishby, Pereira and Bialek (1999); Alemi et al. (2017).
- Latent-state models with a deterministic recurrent path: Hafner et al. (2019, 2021).

**Not proposed and not done:** implementation or training of any of the above, a new split (a development-internal leave-pair-out split would need approval and would stay inside the development units), any target or weighting change, generator changes, held-out access.
