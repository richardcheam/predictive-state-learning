# Round 47 — ContactWorld as a foundation for retaining contact-revealed physical knowledge: assessment

**Decision: reject ContactWorld for this question.** It is a well-resourced visuo-tactile planning benchmark, but none of its released tasks, as implemented and evaluated, has an earlier contact that reveals physical information which is no longer observable and which a later action needs, with the value of retaining it measured by task success. Making one would require changing the tasks (custom simulator development) and training history-conditioned models, both outside this round.

## What was checked (bounded: one paper, its site, its code, its dataset listing)
- Paper: arXiv 2606.13877 v3 (24 Sep 2026, latest), "ContactWorld: What Representations Matter for Vision-Tactile Latent World Models in Contact-Rich Manipulation" (read by a fetch subagent in HTML; GPU and timing details not stated in the paper). Project page contact-world.github.io.
- Code: `PokuangZhou/ContactWorld` at commit `8d0d0edf` (15 Jun 2026), inspected without running (scratch clone, 328 MB with assets).
- Dataset/checkpoints: Hugging Face `Pokuang/ContactWorld` listing via the public API (no download).

## Verified facts
| Item | Finding |
|---|---|
| Checkpoints | Released for all 12 tasks (one archive per task containing all modality combinations), 1.36 to 1.55 GB each. |
| Datasets | Released, 3.6 GB (Object Search) to 22.8 GB (Bulb) per task; 133.8 GB in total. Licence CC-BY-NC-4.0. Teleoperated demonstrations (100 to 201 per task in simulation). |
| Simulator | Isaac Gym Preview with TacSL (ManiFeel tasks, patched), downloaded from Google Drive by `install_cw.sh`; Linux with an NVIDIA GPU required, so nothing runs on this Mac. Training/eval hardware and time are not stated. |
| Success criterion | Simulator state: object and end-effector both within 1 cm and 15 degrees of a **goal state taken from a held-out demonstration segment** 12, 24, 36 or 48 steps ahead (`eval_planner.py`, thresholds 0.01 m, 15 deg). |
| Temporal context | Planning default `--history-size 1` in every released planning script; the model predicts from the current fused latent with a GRU predictor trained at horizon 2. The released models are effectively Markov in observation. |
| Sensory interface | Wrist/front RGB, point cloud, tactile RGB, depth or force field (TacSL), fused by concatenation; JEPA objective; CEM (100 samples, 4 iterations, horizon 6) with replanning at 10 Hz. |
| Randomised hidden properties | None of mass, friction or object stiffness. `randomize_compliance` and controller randomisation are off in the task configs (and compliance there refers to the tactile/contact model, not a task property). Per-episode randomisation: socket position, plug rotation (visible), ball-layout case (two fixed visible layouts), and the Object Search item x-position in {0, 0.05} m inside a box. |
| Independent evaluation data | Goals are sampled from held-out demonstration segments; new start-goal pairs can be resampled with new seeds, but new demonstrations (hence new goals) require teleoperation. |

## The scientific precondition, task by task
1. **Earlier interaction gives information absent from the current image:** only Object Search plausibly (item position hidden in a box, found by contact). Insertion, disassembly and screwing randomise visible quantities; sorting uses two visible layouts.
2. **Information remains relevant to a later action after contact ends:** not in the evaluation as built. In Object Search the item is grasped once found, so it stays in contact and in view; there is no later decision that depends on a no-longer-observable contact fact.
3. **Value measured through task success:** success is matching a future demonstration state shown as a goal observation. The goal image already encodes where the robot must end up, so retained tactile knowledge is not what the success criterion rewards.
4. **Current-observation or short-history baselines cannot already solve it:** cannot be established. The tactile benefit the paper reports is mostly at contact time (largest for Loose Lid, +21.7 points), consistent with current-step tactile information, and Object Search is at floor (8 to 9% for the best models), so a memory effect would not be measurable there.

Conclusion: the presence of tactile sensors does not create the required dependency here, and manufacturing one (e.g. hiding a property and removing it from the goal) is what the round rules out.

## Closest prior art (bounded)
- **Visuo-tactile world models:** Higuera et al., Visuo-Tactile World Models (2602.06001) — touch grounds rollouts under occlusion; OmniVTA (2603.19201) — tactile closed-loop correction during execution; DexTacWAM (2609.24976); Physical Canvas (2610.28613); ContactWorld itself. None, from abstracts and the search snippets read, targets retention of a contact-revealed property across loss of contact for a later decision.
- **Tactile belief state and memory:** belief-space tactile policies with a Bayes filter outperforming recurrent baselines on bottle opening (Keleştemur, Padır, Platt; related 2203.10685); haptic representation as a POMDP state (Sung, Salisbury, Saxena, 1705.06243); active tactile perception through belief-space control (2312.00215); history-aggregating tactile imitation (2303.02646). These address belief from touch, mostly in policy learning, not in a frozen latent world-model planner.
- **Touch-revealed properties:** TacGen (2606.29173) argues touch supplies mass, density and hardness unavailable from vision (representation, not memory or decisions).
- **Memory-conditioned JEPA prediction:** LeMémoire (2611.38780) conditions a JEPA predictor on stored transitions for changing dynamics.
- Memory, multimodal fusion and belief states are established; I claim no novelty.

## The one opportunity, and why it cannot be pursued on ContactWorld
- **Unresolved problem:** whether a latent world-model planner can carry a physical property revealed only by an earlier contact (for example an object's stiffness or mass felt during a first grasp) into a later, contact-free decision, measured by task success, compared with the same planner without that history.
- **Closest existing solution:** tactile belief-state policies (Keleştemur et al.; Sung et al.) solve it for learned policies with filters or recurrence; LeMémoire conditions a JEPA predictor on stored transitions. No released planning-world-model benchmark found here has the natural dependency.
- **Why it matters:** many manipulation decisions (which bin, how hard to grip, which tool) depend on properties that are felt once and then no longer sensed; a predictive representation that discards them fails silently.
- **Resources:** none verified that contain the dependency without building a task. ContactWorld provides checkpoints, data and a GPU-only simulator, but not the dependency.
- **Strong baseline and falsifiable comparison (if a suitable task existed):** same world model and planner with history size 1 versus a history-conditioned model; prediction: if the dependency is real, the history-1 model is at chance on the property-dependent outcome while the history model is not, and an oracle given the property bounds the gap.
- **Cost:** on ContactWorld any execution needs a Linux NVIDIA GPU (paid cloud), the Object Search archives (about 4.9 GB) and, for a history model, training (not authorised). No throughput figures are published, so I give no dollar estimate.
- **Recommendation:** do not invest in ContactWorld for this question. Pursue the question only if the owner identifies a released task with a natural contact-revealed, later-relevant property; otherwise this direction requires environment construction, which is outside current rules.
