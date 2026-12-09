# Research charter

Status: provisional research commitment, December 2026. Amended 2026-12-09 after independent review (decision log round 9).

## Question
Can a compact learned predictive state preserve evidence from experience needed to evaluate alternative future interactions under partial observability and changes in downstream objectives?

We seek a substantive empirical finding, mathematical insight or learning mechanism, not merely a system assembled from existing components. The project is not employer-specific. JEPA is a baseline family, not a prescribed architecture.

## Scope
Initial study: finite-data, capacity-limited action-conditioned predictive learning; objectives withheld during representation pretraining; fixed candidate action sequences; a persistent state carried within an episode. The first experiment (E01) concerns delayed objectives and within-episode memory: objectives withheld during pretraining, compositional utilities over known outcome features, and transfer to new outcome features with limited probe supervision. It does not test cross-episode persistence, continual learning or genuine zero-shot objective generalisation. That predictive models can discard useful information is established prior art, not a contribution of this project. Later, only if justified by evidence: richer observations, multimodality, active perception, planning, cross-world transfer and continuous interactive or embodied systems. Streaming assistants are an application, not the initial research problem. Prior private research notes are not included in this public repository.

## Research conduct
- Search both foundational and recent literature across representation learning, predictive state representations, RL/control, information theory, memory and adjacent fields. Search for disconfirming evidence; trace references and compare assumptions, evaluation protocols and implementations of closest methods.
- Separate abstract-level checks, full-text review, implementation audit and independent replication. Record paper version, date, exact source, overlap, limitations and implication. Do not equate missing search results with novelty.
- State a falsifiable hypothesis, matched strong baselines, data and supervision budgets, rejection criteria and uncertainty before confirmatory experiments. Report failures, alternative explanations and all seeds. Do not adjust thresholds after inspecting held-out results.
- Maintain chronological decisions and evidence, not just a retrospective success narrative. Distinguish proposals from results; record code commit, environment, commands, seeds, dataset hashes, raw metrics and resource use.
- Prefer small controlled tests, then external validation. Reuse existing infrastructure rather than build an elaborate system before the research question is validated.
- An independent reviewer should challenge leakage, fairness, statistical assumptions, novelty and reproducibility. No agent may silently change scope or make a novelty claim.
- Keep the repository minimal. Add dependencies, tooling and abstractions only for a demonstrated need. Do not import an agent harness wholesale.

## Selection criteria (fixed from earlier discussion)
Scientific significance 25%; original contribution potential 20%; feasibility 20%; long-term extensibility 15%; technical/career value 15%; communication 5%. Qualitative judgments until evidence supports scoring. Reject if central contribution is already demonstrated, compute is infeasible, the work is primarily reproduction/integration, no falsifiable hypothesis or fair baseline exists, or meaningful results require the whole roadmap.

## Milestones
M0: preliminary selection complete; not a claim of novelty.
M1: validate environment and memory-dependent task protocol (current). CPU-first, no neural training; exact oracles validate the instrument and are not evidence of representation failure.
M2: train shared-backbone baselines under matched resources. Entry requires the reviewed M1 gate, full-text comparison with the mandatory references in the literature register, and verified hardware.
M3: diagnose representation, predictor and readout failures separately.
M4: only if a robust unresolved failure remains, propose a learning mechanism and adversarially review prior art.
M5: validate beyond the toy environment. No commitment to a specific application or architecture.

Owner approves scientific scope changes and confirmatory protocol. Implementation agent reports evidence; fresh reviewer challenges it. Do not proceed past M1 until its gate is reviewed.
