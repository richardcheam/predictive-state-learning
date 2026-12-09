# Final Research Proposal and Project Plan

Status: **single authoritative draft of the consolidated research proposal and project plan, 2026-12-09; not yet approved.** It consolidates decisions recorded in the [charter](charter.md), [decision log](decision_log.md), [literature register](literature_review.md) and [E01 protocol v0.2.1](experiments/E01/protocol.md), and adds the publication strategy and incremental-writing policy (decision log round 11). Until the owner approves it, those records govern where they differ, and detailed experimental design stays in the protocol. It must eventually read as a standalone document (§10). It authorises no implementation, training, manuscript submission or merge.

## 1. Research problem

**Question.** Can a compact learned predictive state preserve evidence from experience that is needed to evaluate alternative future interactions under partial observability, when the downstream objective is not known while the representation is learned?

**Provisional direction.** Predictive State Learning for Continuous Intelligence: learning persistent, actionable representations that preserve information needed for future interactions under partial observability and changing objectives.

**What is not claimed.** No novel architecture, learning objective or scientific contribution has been established. That predictive models can discard useful information is established prior art (e.g. CALI, arXiv 2612.07779; objective-mismatch and self-predictive representation literature), not a contribution of this project. The closest work, verified at abstract level only, is listed in the literature register; full-text comparison with CALI, LATER, CLWM, Jeen et al. 2025 and Ni et al. 2024 is required before M2.

## 2. Long-term research trajectory

The programme is intended to be cumulative: each stage builds on evidence from the previous one, and a stage begins only if that evidence justifies it. The stages are a direction, not commitments, and any of them may be revised or abandoned on evidence.

| Stage | Focus | Entry condition |
|---|---|---|
| S1 | Predictive representation learning under partial observability with delayed objectives (E01) | Current stage |
| S2 | Persistent predictive states: from within-episode memory to cross-episode persistence | A robust, characterised result from S1 |
| S3 | Multimodal predictive states | S2 mechanism shown to need, or benefit from, more than one modality |
| S4 | Latent reasoning and planning over predictive states | A predictive state whose decision value is established in S1–S3 |
| S5 | Continuous autonomous intelligence: long-lived interactive or embodied systems | Validated components from earlier stages and outside validation |

Streaming assistants remain an application, not the research problem. Cross-world transfer and selective invariance remain later extensions (decision log rounds 4–5).

## 3. Current experiment: E01

E01 asks whether compact predictive states preserve information needed for delayed decisions within an episode, in a custom MiniGrid environment with a finite hidden-factor generator, exact Bayes oracles and controlled evidence load, distractor load, distractor predictability and quantized state capacity. Claim types are limited to objectives withheld during pretraining, compositional utilities over known outcome features, and transfer to new outcome features with limited probe supervision; genuine zero-shot objective generalisation is out of scope. Hypotheses H1–H3 have explicit rejection conditions (protocol §7). Full design: [protocol v0.2.1](experiments/E01/protocol.md).

## 4. Milestones and gates

| Milestone | Content | Gate |
|---|---|---|
| M0 | Preliminary selection | Complete; not a novelty claim |
| M1 | Environment and instrument validation, CPU only, no neural training, Round 6 diagnostic | Protocol §10; exact checks validate the instrument only |
| M2 | Shared-backbone baselines under matched resources | Reviewed M1 gate; five full-text comparisons; thresholds reviewed against development evidence; hardware verified |
| M3 | Diagnose representation, predictor and readout failures separately | Pre-registered H1–H3 analysis; confirmatory split untouched until thresholds are locked |
| M4 | Learning mechanism, only if a robust unresolved failure remains | Adversarial prior-art review |
| M5 | Validation beyond the toy environment | Owner decision on scope |
| P | Publication readiness (§5) | Assessed after any substantive scientific milestone |

The owner approves scope changes, confirmatory protocols, each milestone transition and any submission. An independent reviewer challenges each gate.

## 5. Publication strategy

Peer-reviewed publication is an explicit long-term objective. Publication follows from substantive, defensible scientific findings; it does not drive the experiments, and engineering milestones are not published for their own sake.

### 5.1 When to assess

After each substantive scientific milestone (typically M3 onwards), record a publication-readiness assessment in `research/reviews/`. Possible outcomes: not publishable yet; suitable for a preprint, technical report or non-archival workshop; candidate for a peer-reviewed venue. Infrastructure milestones such as M1 are not assessed for publication on their own, though a validated instrument may become a supporting artifact.

### 5.2 Publication-readiness gate

A candidate for peer-reviewed submission must satisfy all of the following, each recorded with evidence:

1. **Significance and originality.** A clearly stated contribution that is more than reproduction, integration or a renamed known effect.
2. **Verified prior-art comparison.** Closest work compared in full text, with citations and versions checked against primary sources; no novelty claim based on not finding an identical paper.
3. **Mathematical and experimental validity.** Quantities well defined; claims follow from the analysis; leakage, coverage and evaluation artefacts controlled.
4. **Baselines, ablations and uncertainty.** Strong, fairly matched baselines including simple ones (e.g. uniform target weighting); ablations isolating each claimed component; pre-declared primary comparison; uncertainty across configurations and seeds reported honestly, with equivalence tests for null claims.
5. **Reproducibility and artifacts.** Code, configurations, seeds, data manifests and exact commands sufficient to reproduce every reported number; artifacts prepared for release when the venue permits (any release itself requires owner approval).
6. **Limitations and negative results.** Failed hypotheses, inconclusive results and scope limits reported, not omitted.
7. **Independent human scientific feedback** where available (e.g. researchers outside the project), in addition to AI-assisted review.
8. **Venue selection** justified by the contribution's type and audience (§5.3).
9. **Authorship, integrity and AI-assistance disclosure.** Authorship follows substantive intellectual contribution and responsibility; AI tools are not authors; the owner is responsible for all content. AI assistance (e.g. Claude, ChatGPT) is disclosed as the venue's current policy requires, and the repository's review and decision records preserve which contributions were AI-assisted. No fabricated or unverified results, citations or claims.
10. **Explicit owner approval** before any submission, including preprints and workshop papers.

### 5.3 Venues and publication types

Candidate venues, depending on the eventual contribution: ICLR, ICML and NeurIPS (machine learning conferences); TMLR and JMLR (machine learning journals); RLC (reinforcement learning); CoRL and RSS (robot learning, relevant only to embodied contributions in later stages). Venues that judge submissions mainly on soundness rather than perceived novelty may suit rigorous negative or diagnostic results.

Publication types are distinguished:
- **Peer-reviewed archival publications**: main-track conference papers and journal articles.
- **Non-archival workshop submissions**: peer feedback without archival status; they may limit or permit later archival submission depending on the venue.
- **Preprints** (e.g. arXiv): public but not peer-reviewed.
- **Technical reports**: project documents, not peer-reviewed.

Each venue's current call for papers must be checked at selection time for archival status, page limits, anonymity and preprint rules, dual-submission rules, artifact expectations and AI-use policy. These change between years and are not assumed from memory.

### 5.4 Avoiding fragmentation and unsupported claims

One coherent contribution per paper. A single finding is not split across submissions to increase their number, and the same work is not submitted to overlapping archival venues. Claims are limited to what the evidence supports, with prior art credited explicitly.

Venue and deadline are not selected in advance; venue policies and submission requirements are checked when a contribution approaches publication readiness. Owner approval is required for every public manuscript release: preprints, workshop papers, conference papers and journal articles.

### 5.5 Incremental scientific writing

Publication-quality material is developed alongside the research, not reconstructed after experiments end. The research record maintains:
- verified bibliographic references (literature register), and a BibTeX bibliography once a manuscript or technical report needs one;
- mathematical formulations and derivations, with their assumptions;
- explicit hypotheses and assumptions;
- reproducible experimental methods, with exact commands and configurations;
- versioned results, tables and figures, each traceable to a commit, configuration and seeds;
- negative findings and limitations;
- clear labels separating established knowledge, hypotheses, experimental evidence and original contributions.

**Record vs. manuscript.** The research record (charter, decision log, protocols, results, reviews) is complete and chronological. A manuscript is concise and selective: it presents the contribution and the evidence needed to support it, and does not automatically include every intermediate experiment. Material omitted from a manuscript stays in the record.

**LaTeX.** Scientific manuscripts are written in LaTeX, created only when enough verified material exists to justify one, normally at a publication-readiness assessment (§5.1). No speculative manuscripts are created for the long-term stages S1–S5.

## 6. Potential contributions

None is claimed. Each depends on outcomes not yet observed and on full-text comparison with the closest prior art.
- **A characterised failure mechanism**: if H1 and H2 are supported and the gap survives the H3 controls, a quantified account of how distractor predictability and state capacity cause compact predictive states to lose decision-relevant information.
- **A rigorous negative or diagnostic result**: if simple controls (e.g. uniform target weighting) close the gap, an evidence-based account of when the apparent failure disappears.
- **Methodology**: exact-oracle evaluation separating unavailable, discarded, unexploited, uncovered and evaluation-induced failures, most likely as a supporting artifact unless it proves independently significant.
- **A learning mechanism** (M4): only if a robust unresolved failure remains.

## 7. Resources and constraints

- Hardware: Apple M1 (8 GB) and a Linux machine with a Pascal-generation 4 GB GPU. M1 is CPU-first; GPU and PyTorch compatibility must be verified before M2 (decision log round 9).
- Provisional E01 ceiling: ≤ 1M parameters, ≤ 100k training transitions; pilot ceiling 4 GPU-hours or 12 CPU-hours.
- No paid compute, large-scale pretraining, paid APIs or cloud infrastructure without explicit owner approval and a cost cap.
- Minimal repository: dependencies, tooling and abstractions only for a demonstrated need.

## 8. Main risks

- **Crowded prior art.** Several 2025–2026 papers address closely related questions; the contribution may narrow to a specific mechanism or a rigorous diagnostic, or may not materialise.
- **Simple baselines may close the gap.** The Round 6 diagnostic predicts that uniform weighting can resolve a frequency-induced failure in a constructed problem; if this transfers, H1 or H3 may be rejected. That would be an informative negative result, not a reason to change thresholds.
- **Instrument feasibility.** Exact enumeration, sequential-memory counts and capacity pressure may be intractable or ineffective at useful sizes; M1 is designed to find out.
- **Scope creep.** Later trajectory stages must not begin before earlier evidence justifies them.

## 9. Governance

The owner approves scientific scope, confirmatory protocols, milestone transitions, any publication or release, and merging the research foundation. Implementation agents report evidence; independent reviewers challenge it; no agent changes scope or claims novelty on its own. Decisions are recorded chronologically in the decision log.

## 10. Towards a standalone proposal

The proposal must eventually be understandable without the other records. Current state:

| Required content | Current state |
|---|---|
| Scientific motivation | §1; to be expanded with concrete examples |
| Prior art | Register at abstract level; summary of the closest work and its relation to this project to be written after the five full-text comparisons |
| Mathematical foundations | In protocol §3–§4 (oracles, expected value of memory, information requirements); to be summarised here |
| Hypotheses | In protocol §7; to be summarised here |
| Experimental design | §3 summary; detail in the protocol |
| Long-term trajectory | §2 |
| Potential contributions | §6 |
| Publication strategy | §5 |
| Feasibility | §7; profiling evidence from M1 pending |
| Risks | §8 |
| Approval gates | §4, §9 |

