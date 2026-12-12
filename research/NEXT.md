# Next action

Updated 2026-12-12, after PR #11 was merged (`8a1f65a`). This file states only the current state. History lives in the [decision log](decision_log.md) and the [experiment registry](experiments/README.md).

## Current state

- **Experimentation is paused** (since Round 49). Nothing is queued: no experiment, study, investigation or Round 50.
- **The scientific ambition remains active.** Richard's interests are predictive representation learning, world models, multimodal learning, physical intelligence and autonomous decision-making.
- **The next step is the owner's next scientific direction.** Do not choose one yourself.

## Most recent work (all merged to `main`)

1. **Study cycle S01–S07** ([study README](study/README.md), PR #10). The S07 candidate (composing evidence summaries) was not advanced. Its dependent-evidence variant was not investigated.
2. **Documented world-model failures** ([assessment](assessments/documented_wm_failures_2026-12-12.md), PR #11). This was a problem-first evidence collection from V-JEPA 2 v1 and JEPA-WMs v4. Observations:
   - **O1:** prediction quality does not reliably track planning success.
   - **O2:** gradient planners collapse on latent costs where CEM succeeds.
   - **O3:** a viewpoint-dependent error in V-JEPA 2-AC's inferred action axis.
   - **O4 (weak):** contact and grasping failures.

   **Owner disposition.**
   - O3 was assessed and **not advanced**. Unobservable camera extrinsics and ordinary calibration remain plausible, untested explanations, and no residual failure after calibration is documented.
   - O1, O2 and O4 are **retained as documented observations, not rejected hypotheses**. They are not queued, so do not continue through them automatically.

## How to resume

Read [AGENTS.md](../AGENTS.md), then this file, the [retrospective](retrospective.md), the [experiment registry](experiments/README.md), the [study README](study/README.md) and the latest assessment. Then wait for, or ask, the owner's direction.

## Not authorised without Richard's explicit approval

- Any experiment, training, model or architecture development, environment or simulator construction, dataset download, or paid or cloud compute.
- Benchmark searches, broad literature sweeps, or a manuscript claiming an original contribution.
- Reopening or extending any archived investigation: E01, WM01/WM01-A, OC01, LP01, LP02, JW01, or the S07 candidate. In particular:
  - no OC01 normalisation variant, repair run or latent-only model;
  - no E01 held-out evaluation, which stays sealed;
  - no E01 generator expansion;
  - no WM01 probes, adaptation or PokeWorld work.
- Merging any PR or marking it ready.
