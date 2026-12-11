# OC01 Round 39 — physical composition precondition study (local, data-only, no training)

## Answers to the decision requirement

1. **Does a meaningful physical dependency exist? Yes, but it is geometric.** Whether the drawer is open changes where a released block lands: on the floor in front of the closed drawer, in the open tray, or on the lid. Across 1,200 matched pairs, 63% of full-open versus closed pairs end in a different height class and the final block position differs by a median of 8.5 cm (p90 26 cm).
2. **Is it reliably observable? Not in the original observations.** At 64 px with native colours the block is 2 to 6 pixels wide and is missing from 56 to 86% of the moving windows during the expert carry, and the resting outcome is hidden from the front camera whenever the drawer is closed. It becomes measurable in free-fall windows from the front camera at 128 px or more, and only for the visible part of the episode. The drawer's *configuration* is measurable; the drawer's *motion over a 3-step window* is not, at any resolution I tried.
3. **Do the primitive training distributions support a genuine composition test? No.** The A data contain no block (privileged block position undefined in 100% of frames) and the B data no drawer. Neither contains block–drawer contact. A zero-shot test would require inferring an interaction law (support by the tray floor, collision with the tray walls, occlusion by the case) that neither primitive contains.
4. **Do the existing models remain suitable? No.** They expect 64 px frames and original colours, where the key object is not reliably measurable. Re-rendering would invalidate them, and I trained nothing.
5. **Retain or abandon the benchmark for the composition investigation?** **Stop the composition investigation on this curriculum.** The simulator behaves physically (the dependency is real), but the present A/B curriculum cannot distinguish knowledge composition from sequential reuse, and a valid test needs a different curriculum and observation specification, which would be new work rather than a repair. I recommend not repairing further. The benchmark remains valid for the continual-learning results already established (forgetting, replay).

## Correction to Round 38

I wrote that the block "cannot be tracked by colour at all". That was wrong as stated: my Round 38 test compared pixels near the projected block centre with other red pixels at 64 px, where arm pixels contaminated the disc. On real renders, the block is dark red (median RGB 100, 0, 0), distinct from the arm, and a tight colour rule finds it with median centroid error 0.5 px when it is visible and not occluded. The substantive Round 38 conclusion (the drawer-displacement measurement is at the noise floor and the curriculum cannot separate composition from reuse) stands.

## P1 — physical dependency (privileged state, released drawerpnp simulator)

Design: 10 seeds, expert policy brings the block into the gripper after the drawer is open; the same scripted hand motion carries it to one of 6 hold points above the drawer front (z = 0.30 m); then the drawer slide position is set to one of 5 values (closed 0.00, 0.04, 0.08, 0.12, 0.16 m open) and one of 5 identical release actions is applied (open the gripper; open and move ±y or +x for 4 actions; open and move down for 4 actions). 1,200 pairs of matched starts (each against closed), 30 actions each. Scripts `oc01_r39_p1.py`, `oc01_r39_p1_analysis.py`.

**Validity checks (all pairs):** no block–drawer penetration deeper than 1 mm at the start; the hand trajectories are identical across drawer configurations (maximum difference 5×10⁻¹² m); the hand is far above the drawer during setup. Contact monitoring at every physics substep shows **no pair diverges before the block first touches a non-gripper object** (0 of 1,200; an earlier version that sampled contacts only once per action had falsely suggested 28 early divergences, which disappeared at substep resolution). Gripper–block contact distances (median −3.4 mm) are the normal grasp squeeze and appear with the unaltered drawer too. The setup instantaneously moves the drawer while the block is held clear of it; this is a valid physical state (no penetration) but a constructed one, not the result of a robot trajectory.

**Results:** final block position difference against the closed drawer, by opening: 0.04 m open, median 5.4 cm (72% of pairs over 1 cm); 0.08 m, 6.9 cm (69%); 0.12 m, 9.3 cm (80%); 0.16 m, 8.5 cm (86%). Dependency depends strongly on the release (median difference at full open: still 11.0 cm, move +x 10.6, move −y 7.2, move +y 2.4, drop low 14.4; the +y release often lands the block on the lid in both configurations, so the drawer matters less) and on the hold position (over the front of the tray 6 to 18 cm). Resting height class, full open versus closed: closed gives floor 242, tray 28, lid 30; open gives tray 210, floor 60, lid 30 (of 300 each). **Horizon:** the divergence exceeds 1 cm a median 0 actions after the first block–drawer contact (p90 4 actions); with my 0.30 m release height this is 9 actions (0.22 s) after the release command (p10 8, p90 12), a figure that follows from my choice of fall height and is not a property of the benchmark. The 3-step horizon of the existing models is long enough to see the onset only if the window starts just before contact; the eventual resting outcome appears later still.

## P2 — measurement feasibility (real renders; two cameras kept separate; no predicted images involved)

Renders of 5 evaluation expert episodes (370 frames) and 16 release rollouts at 64, 128 and 256 px: native colours, block recoloured magenta (an edit of the loaded model's colour at render time, not a new simulator), and simulator segmentation (ground-truth masks, available only for real renders, so it cannot score predictions). Displacement pairs never cross episode boundaries. Full distributions are in `stage1_results/round39/p2*.json`; key rows:

| Quantity | Result |
|---|---|
| Block width | about 2 px at 64, 4 at 128, 8 at 256 |
| Resting block visibility (hand retreated), top camera | closed drawer 100% at all resolutions; open drawer 47% (64), 69% (128), 75% (256) |
| Resting block visibility, front camera | closed drawer **0%**; open drawer 25% |
| Block, release/fall windows, front camera: fraction of moving 3-step windows with noise below one third of signal | 64 px: 86% native, 97% recoloured; 128 px: 100%, 100%; 256 px: 96%, 96% |
| Block, same, top camera | 64 px: 13% native, 17% recoloured (missing 63 to 70%); 128 px: 29%, 49%; 256 px: 35%, 42% |
| Block, expert carry windows (gripper holds it), front camera | 64 px: 5% (native), 8% (recoloured) meet the target, missing 78 to 86%; 128 px: 57%, 72%; 256 px: 86%, 95% |
| Drawer, static noise (p50 / p90 px) top camera | 64: 0.07 / 0.39; 128: 0.12 / 0.81; 256: 0.26 / 1.61 |
| Drawer, true 3-step displacement p90 px, top camera | 64: 0.47; 128: 0.94; 256: 1.88 |
| Drawer configuration signal (closed to open, centroid shift px, top / front) | 64: 4.3 to 4.9 / 2.1 to 3.9; 128: 8.6 to 9.7 / 4.0 to 7.2; 256: 17 to 19 / 8.6 to 14.5 |
| Dependency signal (closed vs full open, 3-D final block difference, median px, top / front) | 64: 5.1 / 6.5; 128: 10.3 / 12.9; 256: 20.6 / 25.8 |

Reading: drawer motion noise scales with resolution exactly as the signal does, so higher resolution does not help (arm occlusion dominates). Drawer configuration over a long baseline is measurable at every resolution. The block is measurable in free-fall windows from the front camera at 64 px recoloured and at 128 px natively; it is poorly measurable from above, where the arm hides it, and unmeasurable when carried at 64 px. Occlusion also couples the outcome to the drawer state: the resting block is invisible from the front when the drawer is closed, so a reasoning system could infer the drawer state from block visibility rather than physics. These figures are lower bounds on the noise: predicted images are blurrier than real renders, and I did not evaluate any. The 256 px top-camera row with a native 8.9% false-positive rate also shows a naive colour rule can over-detect.

Limitations of P2: small samples (370 frames; 30 to 109 moving windows per cell, 9 to 33 for the top camera), one fixed colour rule fitted on one calibration episode, simple centroid trackers, release rollouts keep the hand above the landing spot in the first set (a second set retreats the hand and is used for the visibility rows).

## P3 — relevance to learned composition

- **Information in A and B:** A shows the drawer's appearance and its sliding; B shows block free fall, support by the table and grasping. Block–tray contact, the tray floor as a support surface, the walls restricting rolling and the occlusion pattern appear in neither (no frame in A contains the block, none in B contains the drawer).
- **Interaction law absent from both:** yes. A model could only predict containment by transferring "support by a surface" from the table to the tray floor, which is a physical prior rather than something identifiable from these data, and I do not assume it.
- **Simple reasoning suffices for much of it:** a hand-written three-number rule (release position and drawer opening amount to resting class: floor, tray or lid, using geometry I read from the model files) classifies the resting class correctly in 80% of open-drawer and 87% of closed-drawer open_still releases against a 55% majority-class rate. So success on such a task would not demonstrate learned knowledge from both primitives; a rule could do it. I wrote the rule after inspecting the same geometry, so this is illustrative, not independent evidence.
- **Horizon:** onset is visible within 1 to 4 actions of contact, within the existing 3-step horizon only for windows chosen around contact; the outcome that distinguishes containment (resting inside) needs longer horizons, and nearly all of the C windows used so far are not around such contacts (Round 38: 1 of 20 branch groups).

## Existing checkpoints

Not evaluated, and not to be, at other resolutions or colours. Higher-resolution and recoloured renders establish feasibility of a future experiment, not compatibility.

## What would be needed (not authorised; not recommended without a new decision)

A different curriculum: primitives that contain the support and containment mechanics separately (for example block on a movable platform), observations at 128 px or more with a distinguishable block, and a measurement that does not depend on the front camera when the drawer is closed. That means new data and new models, so it is a new project rather than a repair of this one, and the evidence does not yet say it would answer the composition question. The latent-versus-pixel objective comparison from Round 38 is independent of this and remains an open candidate.

## Execution record

Local only. Roughly 15 CPU-minutes in total: P1 about 2 minutes per full run (three runs while resolving the contact-monitoring artefact), P2 renders a few minutes. No training, probes, replay sweeps, paid compute or changes to the simulator code (the colour edit is applied to the loaded model at render time only). Held-out manifest untouched; seeds 50000 to 50009 are new. Outputs in `stage1_results/round39/`; scripts `oc01_r39_*.py` hard-code scratchpad paths and serve as provenance.
