# Cumulative component registry

The [Dec 14 design addendum](assessments/physical_knowledge_sources.md#design-review-addendum) rechecks PokeWorld and PhysGuide pins, adds the two online adaptation comparators and flags a split-dependent transport constraint. [Ranked assessment](assessments/physical_knowledge_design.md). Neither benchmark is approved.

## 15 December 2026 · Q1 decision update

At each major scientific decision the responsible assistant proactively discovers and verifies current primary research, revisions, competing benchmarks and implementations before recommending action, independent of owner leads or experimental failures. Preserve dated negative searches and report changes in NEXT and HANDOFF.

[Versioned ledger, release pins and evidence limits](platforms/contactworld/qualification_sources.md#15-december--pre-decision-update). Historical and practical runtime remains ContactWorld 8d0d0edf. Closest decision diagnostic is the revised action-ranking study v2. Reuse its observed endpoint control only. AnyGoal v2 and Fast-JEPA v2 with DynaGoal offer separate generalization and latency controls. 360°-JEPA addresses geometry. Counterfactual World Models, executable memory and continual spatial models address different conditioning regimes. WorldTruth and RoboWorld100 expand failure and play evaluation. No new component demonstrated strongest on this matched peg decision. No migration or new experiment follows.

## Verification procedure

Before recommending an architecture, pretrained encoder, learning objective, world model, dataset or benchmark, independently update the relevant entries. Recheck them at major architecture selection, protocol freeze and publication. Owner-supplied papers supplement the search. Record dates, queries, scope, exclusions, inaccessible evidence and changes since the previous check, including searches that found no update.

1. Check publisher and preprint revision histories, corrections, successor papers, independent comparisons and competing approaches outside the original method family. Follow references and forward citations. Check official repository releases, default-branch changes, model and dataset revisions, benchmark splits and evaluation code. Distinguish announced, released, reproducible and locally validated artifacts.
2. Append a dated assessment with primary links, paper version and evidence location, implementation commit, released weights or data revisions, artifact hashes where available, licenses, limitations and suitability. State what was read directly, reported by authors, independently reproduced or available only through summaries.
3. Give four separate judgments for the specific requirement. Identify the **historical baseline** actually used, the **latest available** release and successors, the **strongest demonstrated** approach under comparable evaluation conditions, and the **most practical** option under the current compute, access and cost constraints. Document competing methods, matched inputs, splits, feedback budgets, metrics and resource estimates. Mark unresolved comparisons explicitly. A release date or unmatched leaderboard score cannot establish superiority.
4. Explain what an improvement contributes to the existing objective, what it would cost to adopt and which assumptions need revalidation. Preserve earlier pins and decisions. Link the assessment to the relevant opportunity and decision record. Discovery alone gives no authority to alter a frozen protocol, implement or spend.

## Historical inventory · 2026-12-14

These entries consolidate earlier primary-source inspections and execution records. They carry no current ranking. Latest releases, strongest comparable methods and present-day practical choices remain unassessed pending a specific requirement and fresh review. Short identifiers link to exact revisions. The [P0 source audit](assessments/smolwam_p0_readiness.md) records full hashes, licensing and inspection scope.

| Component and evidence date | Verified historical version and released artifacts | Suitability, competing approaches and limits |
| --- | --- | --- |
| SmolWAM · Dec 12–14 | [Paper v2 §§3–5](https://arxiv.org/html/2610.13740v2), [source dde1e5b](https://github.com/iitimii/SmolWAM/tree/dde1e5bfe35c439499343c6d70e9cd32c96d0b36), [weights, text cache and config c269c6e](https://huggingface.co/timiiowolabi/SmolWAM/tree/c269c6e3a9c113b2b04187daf977c09486e2eadc) | Locally documented [working reference](platforms/smolwam/p1_result_2026-12-13.md). Joint forecasts leave arbitrary action scoring unverified. Compare adapted Cosmos, compact action-conditioned models and JEPA policies under matched conditions. |
| Visual encoding and decoding · Dec 12–14 | [Wan2.1 VAE 37ec512](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B/tree/37ec512624d61f7aa208f7ea8140a131f93afc9a), Wan2.1_VAE.pth | Used with the pinned controller. Other encoders require interface and behavioural validation. No comparative encoder evaluation. |
| Distillation and teacher · Dec 12–14 | [Training objectives dde1e5b](https://github.com/iitimii/SmolWAM/blob/dde1e5bfe35c439499343c6d70e9cd32c96d0b36/smolwam/train/train.py), [Cosmos weights cb689ec](https://huggingface.co/nvidia/Cosmos-Policy-LIBERO-Predict2-2B/tree/cb689ec0e3347c13667d70a78a3447388f5c3bb8), [planning code 18a2acc](https://github.com/NVlabs/cosmos-policy/tree/18a2accadf4e7a3531e56754102af5a24d2316da) | Source and metadata inspected. The adapted one-pass teacher and iterative Cosmos differ. Auxiliary-loss ablations leave the independent effect of forecast distillation unresolved. No local teacher training or evaluation. |
| Demonstrations · Dec 12 | [LIBERO-Cosmos-Policy b463cbd](https://huggingface.co/datasets/nvidia/LIBERO-Cosmos-Policy/tree/b463cbd5d114909e4daea65eb03bed9787290042/success_only), success-only HDF5 | Metadata inspected. Success-only selection limits evidence about failures. No comparison with mixed-outcome data. |
| Benchmark · Dec 12–14 | [LIBERO 0.1.1](https://pypi.org/project/libero/0.1.1/), [meshes 9000134](https://huggingface.co/jadechoghari/libero-assets/tree/90001343cb134b7e26e18fde0fa2416f3ed6e6a3), [frozen states and tasks](platforms/smolwam/branching_manifest.json) | Automatic outcomes and replay verified on the pinned L4 setup. The [eight-start ceiling](assessments/smolwam_branching_closeout_2026-12-14.md) limits discrimination. Alternative benchmark suitability remains open. |

Use the [cumulative literature record](assessments/smolwam_prior_art_2026-12-13.md) and [compression comparison](assessments/decision_preserving_predictive_compression_2026-12-14.md) for prior competitors and evidence limits. Keep new verification entries here and detailed comparisons in the linked assessments.

## 2026-12-14 · acquired physical knowledge

The [versioned evidence ledger](assessments/physical_knowledge_sources.md) extends this registry with paper revisions, source pins, artifact metadata, licenses and gaps. See the [qualification matrix](assessments/physical_knowledge.md#benchmark-qualification) for the corresponding sensor and decision audit.

| Judgment | Finding |
|---|---|
| Historical | SmolWAM/LIBERO remains a reference for autonomy and replay. No inherited qualification for changed physical dynamics. |
| Releases checked | V-JEPA 2.1 dense features, 2-AC and JEPA-WMs have distinct contracts. PhysGuide source and both estimator weight listings found. Official VIP-Bench and RoboTwin-Phys runtime releases unresolved. |
| Strongest directly relevant evidence | ReuseMem for late visual requests, LeMémoire for cross-episode dynamics and PhysGuide for acquisition. No common selective-revision comparison or verified overall leader. |
| Practicality | PokeWorld is inspectable at low cost but lacks the target behaviour. PhysVarBench has a credible decision interface and substantial runtime requirements. No component or benchmark selected. |

### Dec 14 · Route B final qualification

[PokeWorld source](https://github.com/tantansir/latent-world-model-identifiability/blob/9537ee017fe73676e5803286544600c66f5cad2c/exp/e001_xmodal_jepa/pokeworld.py) HEAD rechecked at `9537ee017`. [Final analysis](assessments/route_b_qualification.md) uses Gymnasium-Robotics `600a0b425` FetchSlide XML and success threshold only for independent geometric scale. No Fetch runtime, assets, model or license dependency adopted. Neither environment is selected. Revisit only under a new decision.

## 2026-12-14 · visual–tactile predictive deployment

[Exact release register](assessments/contactworld_system_sources.md) and [system assessment](assessments/contactworld_system.md). Historical ContactWorld pin `8d0d0edf` still current, paper v3, HF `6587189d`. The PC+TacFF peg release is the closest practical fit to paired sensory input and candidate planning among the inspected systems. No matched superiority claim. JEPA-WMs and RoboJEPA provide visual planning comparators. TouchCompass inference availability unresolved. Historical prelaunch restrictions were superseded for private evaluation only. [Actual L4 deployment](platforms/contactworld/deployment.md) completed, [sustained demonstration failed](platforms/contactworld/s2.md). TacSL distribution coverage remains unresolved. [Q1 evidence update](platforms/contactworld/qualification_sources.md) dated 15 December adds TacPAC and earlier action-conditioned regrasping. Round 47's separate memory finding stands.
