# Memory-conditioned predictive models for transferable knowledge — opportunity assessment (Round 30)

Status: literature and feasibility assessment only. No training, new architecture, experiment implementation or purchase. WM01-A is closed (see [wm01a_report.md](wm01a_report.md)). Date 2026-12-11.

## 1. Recommendation

**Do not continue now; keep one narrow candidate on hold and reject everything broader.** The question "can a memory-conditioned model tell reusable experience from obsolete or harmful experience after the environment changes?" is partly answered in each of seven recent papers, in different regimes, and the closest implementation (LeMémoire) has no released code, checkpoints or benchmark. The one gap I can defend is narrow: an evaluation of whether the *relevance rule* of a memory-conditioned latent world model discriminates compatible from incompatible past experience, judged by downstream planning utility. It is cheap only if LeMémoire's artifacts appear. Re-check the releases; otherwise reject.

## 2. What the papers do (read this round; truncated or summary-only parts flagged)

| Paper | Model / memory | How relevance is determined | Handles obsolete or harmful memory? | Cross-interaction transfer? | Code, checkpoints |
|---|---|---|---|---|---|
| **LeMémoire** 2611.38780 (28 Nov 2026, arXiv only) | JEPA world model (LeWM, temporal straightening), frozen encoder; per-world memory of transitions, trained reader gives a dynamics code that conditions the predictor; no test-time weight updates | **Learned attention** over all rows; no top-K, no prediction-error gate (verbatim). Evaluated by planning success on ShiftedWorlds | Assumes dynamics are fixed within a world; no eviction. [Summary only] memory from another world can drop success below empty memory | **Not tested** across worlds in verbatim text; same-world across goals only | "Will release" code, checkpoints, ShiftedWorlds; none linked (project page not fetched) |
| **Zeva** 2608.30880 (31 Aug 2026) | Frozen foundation policy plus causal transition encoder and dual-timescale memory | Top-K cosine on a learned phase token; merge on phase **and** effect similarity (authors call retrieval "a learned retrieval heuristic") | No eviction, decay or conflict handling in the equations read; memory cleared per episode | Abstract claims generalisation across tasks; supporting cross-task swap result is summary only | None linked |
| **ReuseMem** 2611.21115 (16 Nov 2026) | Frozen π0.5 VLA; non-parametric visual memory; learned reader | **Downstream utility**: retrieval supervised by how well evidence supports expert-action prediction (verbatim); appearance only decides storage sharing | No forgetting or pruning; "no earlier entry is evicted" [summary] | Reuse across goals on one recording; cross-domain not reported | Project page only; no code link found |
| **PhysMem** 2602.20323 (v6 May 2026) | VLM planner, test-time memory of experiences, hypotheses and principles; no weight updates | Symbolic filtering plus outcome-consistency check [summary] | **Yes, explicitly:** hypotheses are verified against new observations, promoted at ≥3 supporting episodes, refuted at ≥2 contradicting, principles decay [mostly summary]; ablation without verification −12 points [summary] | "Prior principles help when physics are similar; adaptation is essential when dynamics change" (verbatim); success 10% to 40% on novel ball types | None found; no cost reported |
| **Changepoint-Aware World Models** 2609.18950 (workshop) | DreamerV3 on one DM-Control task | CUSUM on dynamics loss; coarse flush of old replay by age | Detects shifts, not items; forgetting helps only when shift is severe (no help at ×1.5) | None | None linked |
| **What Should World Models Forget?** 2610.03713 (workshop) | Framing and protocol only, no experiments | Stratify knowledge by invariance timescale | Proposes probe-based invariant retention and revision latency; no results | None | Website only |
| **Adaptive Memory under Sparse Model Changes** 2611.21879 | Tabular MDPs | Per-entry confidence-set consistency; keep the longest history that passes | Yes, per entry, with guarantees; small tabular experiments (summary only) | None | None linked |

Not read: PDFs, project pages, appendices on compute (LeMémoire App. G), most of PhysMem's appendices. Several summary-only numbers conflicted with verbatim text (for example LeMémoire's 50% baseline in the abstract against 54.3 in Table 1); I did not rely on them.

Also relevant, from search results only (not read): multi-model RL with change-point detection and reuse of past models (Chartouny et al. 2025 preprint), minimum-delay adaptation with context detection (Alegre et al. 2021), and associative-memory JEPA (2610.19683).

## 3. The five checks

1. **What defines relevance:** learned attention (LeMémoire), phase/effect cosine similarity (Zeva), downstream expert-action utility (ReuseMem), outcome consistency with verification (PhysMem), dynamics loss and age (CAWM), confidence-set consistency (tabular). **No paper compares these definitions head to head on one benchmark**, and none uses appearance as the relevance criterion except storage sharing in ReuseMem.
2. **Transfer between different physical interactions:** not demonstrated in verified text anywhere. Zeva claims it (summary evidence), PhysMem shows principle transfer when physics are similar, LeMémoire explicitly does not test it.
3. **Recognising and avoiding harmful history:** PhysMem (verification and refutation) and the tabular paper (confidence sets) do; LeMémoire reports harm from mismatched memory (summary only) but has no mechanism; Zeva and ReuseMem never delete.
4. **Implementations:** none of the seven provides a verified public repository, checkpoint or benchmark in the text read. The only runnable pieces are the official LeWM checkpoints (pusht, cube, tworooms, reacher) and the `stable-worldmodel` environments from WM01.
5. **Strongest alternatives and reasons to reject:** see sections 5 and 6.

## 4. Strongest candidate (if pursued)

**Memory-compatibility evaluation for a LeMémoire-style reader** (no new method): with a memory-conditioned LeWM predictor, build memories that mix compatible and incompatible experiences (same versus different hidden dynamics, same versus different interaction type), and measure (a) harm and benefit in downstream planning success against an empty-memory control, (b) whether the reader's attention mass discriminates compatible from incompatible rows, compared with simple filters (recency window, per-row prediction-error filter, appearance similarity, oracle compatibility). Relevance judged by planning utility, prediction quality and appearance separately. This tests exactly what the papers leave open (checks 1 to 3) without proposing an architecture.

## 5. Evidence against

- **Dependency on unreleased artifacts.** LeMémoire's reader, shifted-world suite and checkpoints are promised, not available; reimplementation from the paper is possible but is the dominant cost and risk, and a reimplementation that fails would not be informative about the original.
- **Partial answers already exist** (PhysMem verification, CAWM forgetting, per-entry confidence sets, LeMémoire's own mismatched-memory result), so the finding "mismatched memory can hurt and a learned reader may not detect it" is partly known.
- **Controlled shifts are limited.** PushT in `stable-worldmodel` exposes damping, centre of gravity, scale and colours, with mass hard-coded and friction not exposed (WM01 feasibility); varying more physics needs simulator changes, and compatibility labels are simulator-defined privileged information.
- **Evaluation-only contributions are low novelty** and the field moves fast (these papers are 1 to 12 weeks old; most are preprints or workshop papers); scooping risk is high.
- **Track record here:** the neural attempts in E01 and WM01-A produced negative results; local hardware cannot train this; conclusions about unfamiliar-dynamics detection from WM01-A do not carry over.
- **Verification limits:** most of my evidence about the papers' negative and cross-task claims is from truncated pages or summaries.

## 6. Practical feasibility and cloud cost estimate (nothing purchased)

- **Local (M1, 8 GB):** inference with LeWM checkpoints works (WM01); training a reader and predictor does not.
- **What a first study needs:** official LeWM encoder (frozen) and predictor checkpoint (72 MB for pusht); the PushT dataset (13.1 GB compressed, about 40 GB or more decompressed) and, for other worlds, the matching datasets; a reader (small: LeMémoire's is a per-row MLP with attention pooling and a 16-d code, per the paper); controlled shifted worlds; a planning evaluation with the CEM planner.
- **GPU estimate (my estimate; the paper's compute appendix was not read):** one 24 GB consumer GPU or one A100 80 GB is enough because the encoder is frozen and embeddings can be cached. A reproduction of the training plus a compatibility study with ablations and several hundred planning episodes per condition: roughly 20 to 80 GPU-hours.
- **Price ranges from web search (sources disagree; verify live):** RTX 4090 about $0.34 to $0.74 per hour (RunPod community versus secure); A100 80 GB about $1.4 to $1.6 on specialist clouds and $2.8 to $5 at larger providers; H100 about $2.1 to $4.4. At those rates the study costs about **$10 to $50 on a 4090 or A100 specialist cloud** (up to about $150 on H100 or hyperscaler pricing), plus roughly 100 GB of storage. The engineering effort (reimplementation, simulator control, planning harness) is larger than the compute cost.

## 7. Verdict and trigger

**Reject as a research direction for now; hold the evaluation of section 4 as a conditional candidate.** Proceed only if (a) LeMémoire releases code, checkpoints and its shifted-world suite (or an equivalent public memory-conditioned latent world model appears), and (b) the owner accepts an evaluation-style contribution with the novelty risk above. A first step then would be a no-training audit of the released reader's attention on mixed-compatibility memories, which would cost under a day of cloud GPU time. Re-check the project pages (not fetched here) before any decision.
