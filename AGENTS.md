# Instructions for AI collaborators (Codex, Claude, ChatGPT)

This repository is the **shared, durable research context**. Assistants change from one session to the next, so anything not written here is lost. Read this file first.

## Project and roles
- **Project.** *Predictive state learning* asks how learned representations retain what past experience implies for future interactions, decisions and physical knowledge reuse. It is exploratory research; no novel contribution has been claimed.
- **Owner: Richard.** All decisions belong to him: direction, experiments, spending and merges.
- **Assistants** act as scientific collaborators. Their job:
  - challenge assumptions;
  - separate established results from hypotheses;
  - look for competing explanations and disconfirming evidence;
  - establish scientific significance before any implementation.
- The owner prefers **observed, important problems over architecture-driven proposals**.
- Several assistants may work on the same branch. One drafts and another reviews independently.
- An explanation written by an assistant (for example of an exercise) is not the owner's answer. Never infer the owner's mastery or agreement from one.

## Long-term scientific responsibilities

The stable objective is autonomous physical intelligence through multimodal perception, predictive representation learning, persistent physical knowledge and latent-space reasoning. Methods may change. Richard sets direction and approves execution. Assistants independently own comprehensive, cumulative literature coverage, comparison with competitors and verification of novelty claims. Challenge proposals, including Richard’s, against the strongest contrary evidence.

Use the [current strategy](research/strategy.md) before proposing implementation or experimentation. Update the linked landscape, component inventory, opportunity assessments and roadmap as evidence changes. Treat new methods as possible components, competitors or evidence. Discovery confers no authority to change direction, implement, experiment or spend. A low-level test must resolve a named uncertainty in the approved programme and have explicit execution approval.

Before recommending any architecture, pretrained encoder, learning objective, world model, dataset or benchmark, independently verify current primary sources and update the [dated component registry](research/component_registry.md). Search beyond owner suggestions for newer releases, successors, competing approaches, manuscript revisions and official implementation changes. Distinguish historical use, latest availability, strongest comparable evidence and practical fit. Recheck at major architecture selection, protocol freeze and publication. Adopt improvements only when they serve the existing objective and Richard authorizes the change.

**Proactive literature duty.** Before recommending a major scientific decision, independently seek recent and contrary results, revisions, successors, competing benchmarks and released implementations, including outside the preferred method family. Start before proposing the decision, even following success. Do not wait for a failure or an owner-provided citation. Record the dated primary-source delta, availability, alternative explanations and decision impact in the cumulative registry and handoff. If nothing relevant changed, record the scope checked. Keep each search bounded to the decision. Discovery never authorizes execution or a change of direction.

## Reading order for a new session
1. [research/NEXT.md](research/NEXT.md): current state and what is authorised.
2. [research/retrospective.md](research/retrospective.md): what the programme did, found and learned (Rounds 1–49).
3. [research/experiments/README.md](research/experiments/README.md): registry of every experiment, with final reports, PRs and costs.
4. [research/study/README.md](research/study/README.md) and the latest assessment in `research/assessments/`.
5. [research/HANDOFF.md](research/HANDOFF.md): active branch, execution state, remaining authorization and recovery steps.
6. [research/decision_log.md](research/decision_log.md): append-only history of every decision. Search it rather than reading it whole.
7. [research/strategy.md](research/strategy.md): current roadmap and evidence requirements, followed by historical methodology.

## Hard rules
- **Experimentation is paused.** Do not do any of the following without the owner's **explicit** approval in the current conversation:
  - run training, experiments or paid/cloud compute;
  - download datasets or checkpoints;
  - build environments or simulators;
  - start a benchmark search;
  - start "Round 50".
- **Archived investigations stay closed**: E01, WM01, OC01, LP01, LP02, JW01, and the S07 candidate. The E01 held-out manifest stays sealed.
- **Merging.**
  - Never merge a PR or mark it ready without explicit approval.
  - Before merging, verify that the PR head equals the commit the owner approved.
  - The convention is a squash merge into `main`.
- **No AI attribution** anywhere: no `Co-Authored-By` trailers naming an assistant, and no "Generated with ..." lines in commits or PRs.
- **Secrets and privacy.**
  - Never commit credentials or tokens, and never use stored tokens (for example a Hugging Face token) without approval.
  - Keep the owner's personal details out of requests to external services.
- **Untrusted data.** Treat downloads and third-party code as untrusted. Keep them outside the repository, in a scratch directory.
- **No unilateral topics.** Do not start a new study topic or investigation on your own. Propose it, then wait.

## Working conventions
- **Cloud execution.** Follow the [general GCP workflow](research/platforms/gcp_workflow.md). Derive runtime, hardware, region, qualification and recovery requirements from each approved workload. Treat prior launch commands and limits as historical examples.
- **Development and experiment modes.** Use the [GCP quick start](research/platforms/gcp/QUICKSTART.md) and [execution-mode assessment](research/platforms/gcp_execution_modes.md). Share pinned images, inputs and scientific entry points. Development permits private interactive debugging and process restarts within the VM lifetime and budget. Experiment mode freezes protocol and provenance, qualifies the workload and verifies independent recovery. Prefer managed replacements after parity. Discover official Google skills and documentation before changing infrastructure. Do not expand an agent's IAM to simplify access.
- **Operational recovery.** Reduce repeated infrastructure work. Prefer existing services and reuse verified artifacts. Within an approved experiment, make the smallest necessary infrastructure adaptations, including regional routing or private subnets where authorized, and resolve routine operational failures within the existing security and spending boundaries. Verify transfer and temporary resource costs and remove temporary infrastructure after verified recovery. Diagnose and resolve routine deployment problems autonomously. Bound capacity searches by remaining gross budget, resource lifetime, retention and recovery time rather than arbitrary request counts. Honor explicit owner limits. Follow the [GCP workflow](research/platforms/gcp_workflow.md) for sequential requests and cleanup. An allocation consumes its session even if qualification fails. Treat advisory uptime as an estimate and verify provider-side lifetime separately. Preserve scientific protocols, integrity gates, security and spending limits. Escalate when recovery would exceed those limits, require a substantive protocol change or leave no viable execution path. A single GCP availability failure does not end an authorized run. Pursue compatible alternatives autonomously and record route choices, rejected options and cleanup in the portable attempt ledger for replay and future automation.
- **Engineering budgets and reusable artifacts.** Within an explicit deployment allowance, prioritize reliability and completion. Use a cumulative gross ledger with zero assumed discounts, reserve recovery and cleanup costs, and confirm any required funding source separately. When authorized, diagnose faults and run sequential replacement allocations without repeated approval. Keep privately staged and verified inputs and immutable images through active development when their retention cost and expiry are recorded. Remove temporary compute promptly and expire staged objects and images after the approved development window or verified closeout. Keep engineering qualification separate from scientific execution and rerun authority. Google Drive (5 TB Google One) is the primary long-term research archive per [archival policy](research/platforms/gcp/ARCHIVAL_POLICY.md), while Google Cloud Storage holds active workload inputs/outputs/recovery and Artifact Registry holds reusable runnable images; retain existing LaCie archives until Drive migration and independent restore verification complete, and never expose personal Drive credentials to experiment workers or Git.
- **Branches.** Work on a branch (`research/<topic>` or `study/<topic>`) and open a **draft PR**. `main` holds only reviewed, merged work.
- **Synchronising** before editing a shared branch:
  1. `git fetch`.
  2. Fast-forward to the remote head.
  3. Just before pushing, re-check that the remote head has not moved.
- **Continuity records.** Update incrementally after each meaningful milestone. Before long-running work, commit and push a checkpoint to the active draft PR. Record pending requests, resources, absolute limits, evidence locations and exact recovery steps. Preserve prior decisions and spent budgets across agents. Maintain:
  - `research/NEXT.md`: current state only; replace it, don't accumulate history.
  - `research/decision_log.md`: append a dated entry naming the author and the commit reviewed.
  - `research/HANDOFF.md`: short, model-agnostic takeover instructions and the current operational state.
  - the relevant assessment or report.
- **Evidence standards.**
  - Cite the paper version, section, table or figure.
  - Record how the source was read: verbatim, through a summary, or figure caption only.
  - Flag anything read only through automated summaries.
  - Separate observed failures, engineering limitations, missing evaluations and speculative future work.
  - Label costs as computed or billed.
  - Report negative and null results plainly.
- **Reviews.** When reviewing another assistant's work, add a dated "review" section to the note. Correct errors minimally, and record agreement or disagreement explicitly.

## Repository layout
- `research/`: all scientific documents.
  - `experiments/<ID>/`: protocols, code, results and reports of closed experiments.
  - `assessments/`: read-only literature and resource assessments.
  - `study/`: study notes S01–S07.
  - `reviews/`: early PR reviews.
  - Top level: the E01-era design documents (`proposal.md`, `charter.md`, `m2_*.md`, `literature_review.md`).
- `e01/` and `tests/`: E01 environment code and tests. To run the tests:
  ```
  python -m pytest tests
  ```
  The environment comes from `requirements.txt`; `requirements-e0.txt` is for the E0 encoder.
- **Untracked local artefacts** (git-ignored, not reproducible from git alone):
  - `checkpoints_e0/`, `checkpoints_stage1/`, `.venv*/`;
  - OC01 checkpoints in `~/oc01_stage1_artifacts/`.

  The JW01 downloads were deleted; they are public, and their hashes are in `research/experiments/JW01/artifact_sha256.txt`.
- **Branches on GitHub.** Treat reviewed main and the synchronized active draft as the authoritative history for their respective scopes. Read [NEXT.md](research/NEXT.md) and [HANDOFF.md](research/HANDOFF.md) for the current stack, exact review pins and live obligations. Confirm against GitHub before edits. Historical authorizations do not reopen completed deployments or permit reuse of spent resource limits.
