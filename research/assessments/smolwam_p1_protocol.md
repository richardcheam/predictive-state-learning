# Proposed P1 protocol · SmolWAM on LIBERO · v0.1

**Pending independent review and Richard's execution and spend approval.** Establish that the released policy autonomously completes manipulation tasks in a reproducible simulator setup, records intelligible video, and can render a forecast. This is a platform check using a selected smoke set. It provides limited evidence about published headline success, generalization, or improvement.

## Prepare and freeze the run

Use the [readiness report](smolwam_p0_readiness.md) inputs and the [operating plan](smolwam_cloud_and_data.md). Before a GPU session, prebuild the Linux x86-64 image using a pinned base digest, Python 3.11, PyTorch 2.7.1 cu128, a resolved hash-locked dependency set, FFmpeg and EGL/GLVND runtime libs. Use the official cu128 wheel index and verify host driver compatibility. [PyTorch release wheels](https://docs.pytorch.org/get-started/previous-versions/) · [NVIDIA container graphics](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/docker-specialized.html) Install the pinned SmolWAM package with the LIBERO dependencies and LIBERO 0.1.1 with `--no-deps`, following `scripts/install_libero.sh` without its final import until inputs are staged. Freeze image digest, driver expectation, git commits, package list, input SHA-256 manifest, episode plan and output cap. The image and lock are P1 preparation artifacts. P0 did not build them.

Stage exactly the three release files and the VAE separately. For approved staging, use the pinned Hugging Face revisions via `hf download REPO FILE... --revision REV --local-dir DIR` and stage the pinned LIBERO mesh snapshot into the evaluator user's `~/.cache/libero/assets` (the PyPI resolver's cache path). Verify all file hashes, the LIBERO package initial-state files, the expected mesh directories and access policy. Use anonymous public downloads and `HF_HUB_OFFLINE=1` during evaluation. Verify the thirteen relevant instructions (the twelve selected tasks and sample) resolve from the release cache. Record encoder ID from the release config. A cache miss or undeclared input is a setup failure. No demo HDF5, teacher or training package is needed.

Mount inputs read-only and use fresh output directories. Use `MUJOCO_GL=egl`, `PYOPENGL_PLATFORM=egl` and NVIDIA container capabilities `compute,utility,graphics`. Record the actual mount layout and user. Smoke-check `nvidia-smi`, CUDA/bf16, EGL renderer/vendor, package versions, CUDA and driver, host RAM/disk, and FFmpeg. Make sure rendering uses the intended backend and measure renderer memory separately where feasible. Record two camera frames and the proprioceptive vector from one pinned initial state after reset and ten dummy steps. Require finite state, two nonblank, correctly oriented 256 px RGB views and a false initial task-success predicate. Use the environment's `check_success()` on termination alongside the evaluator's `done` and record disagreement as an integrity failure. LIBERO 0.1.1 uses the same predicate to set done, so this detects plumbing errors. Verify a successful rollout separately by reviewing task completion in its video. Inspect post-reset object poses/camera frames for consistency on repeat reset, distinguishing reset noise from protocol integrity. Provide the driver-level time limit even for preflight because simulator reset can retry.

## Commands and episode manifest

Run from the pinned SmolWAM checkout in the prepared environment with `MODEL_DIR`, `VAE_FILE` and `OUT` set to absolute paths. Enable shell error propagation and preserve command exit codes when logging. Commands below document the upstream reference. For P1 use the [instrumented supervisor](../platforms/smolwam/README.md), which calls the same upstream episode loop and stages per-case records.

```bash
set -euo pipefail
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONHASHSEED=195 HF_HUB_OFFLINE=1
export SMOLWAM_WAN_VAE="$VAE_FILE"
python examples/quickstart.py --model "$MODEL_DIR" --device cuda --dtype bf16
python examples/world_model.py --model "$MODEL_DIR" --device cuda --dtype bf16 \
  --out "$OUT/preflight/sample_forecast.png"

for case_id in libero_spatial:0 libero_spatial:4 libero_spatial:8 \
  libero_object:0 libero_object:5 libero_object:9 \
  libero_goal:3 libero_goal:5 libero_goal:9 \
  libero_10:3 libero_10:4 libero_10:8; do
  suite=${case_id%:*}
  task=${case_id#*:}
  episode_dir="$OUT/episodes/${suite}_${task}_0"
  mkdir -p "$episode_dir"
  timeout 300s python -m smolwam.eval_libero --model "$MODEL_DIR" \
    --tasks "$case_id" --num_trials 1 --seed 195 --device cuda --dtype bf16 \
    --save_video_dir "$episode_dir/video" --video_every_step \
    --out "$episode_dir/upstream.json" > "$episode_dir/evaluation.log" 2>&1
  # The execution driver must stage and verify this episode before continuing.
done
```

The selection is upstream `--protocol smoke` (three tasks per suite, trial/index 0). The first spatial case serves as the timing episode and counts once. Upstream's shell script runs four suites concurrently and only writes JSON at process end. The proposed serial one-case commands deliberately reload per episode for recovery and portable timing on a single GPU. Compare logical task/outcome coverage and report process/isolation differences. Do not compare timing directly to the warmed author benchmark. If reload dominates, record it separately. The official command equivalent for a single combined invocation is `python -m smolwam.eval_libero --model "$MODEL_DIR" --protocol smoke --seed 195 --device cuda --dtype bf16 --out "$OUT/smoke.json"`. P1 runs the per-case commands only.

Pin state file SHA-256 and trial index, record seed 195, env seed 0, evaluator's per-step seed reset to 0, resolution, settle count 10, control rate 20 Hz and step ceilings of 220/280/300/520. Use upstream chunk and gripper semantics. The load check requires finite (16,7) actions with a binary gripper and finite (2,16,28,28) future latents on the sample. Require two correctly rendered forecasts in the sample composite. A short pre-P1 instrumentation review should confirm assertions and metrics hooks without modifying model or controller behaviour.

## Capture and acceptance

Upstream provides per-episode success, steps including settling, mean model latency, per-invocation wall time excluding initial model load, RSS and PyTorch peak allocated CUDA memory, plus side-by-side primary/wrist MP4s on the proposed command. Capture process wall, load time and timeouts externally. Use a minimal observational wrapper around `load_policy`, `make_env` and `run_episode`, reviewed before execution, to log executed actions, simulation time, terminal predicate, action count, actual model call count, each synchronized query latency, initial state hash and termination reason. Preserve raw evaluator output and record any instrumentation deviation. If the wrapper is unavailable, the raw command still supplies an engineering smoke check. Mark unavailable measurements as null and leave full P1 acceptance pending. The 20 Hz video represents simulator step timing and does not include inference pauses.

Collect forecasts from a fixed query (first full chunk of the timing episode) by requesting the forecast from the same action-producing query, saving it, and decoding outside measured rollout timing. Save current/forecast/actual endpoint views on aligned preprocessing at step +16. Mark early termination or missing endpoint explicitly. At least one aligned rollout comparison is required. Use query 1 of spatial task 0, with query 1 of object task 0 as the fallback if the first endpoint is unavailable. If both endpoints are unavailable, preserve the smoke evidence and report incomplete P1 without rerunning failed episodes. The bundled sample forecast is an additional sanity check. No offline held-out forecast benchmark is part of P1.

Record 12 planned cases and all attempts using the [record contract](smolwam_cloud_and_data.md). Acceptance requires coverage of all 12 with valid terminal records and readable video, consistent simulator termination and success checks, at least one independently verified successful autonomous manipulation, and an intact artifact manifest plus sample forecast. Report the exact numerator and suite breakdown. Upstream's 10/12 is a rough reference. A zero-success run fails demonstration. Results well below the upstream reference require investigation of setup/revision deviations and preclude a fidelity claim even if a demonstration succeeded. No selective retries of policy failures.

Stop on invalid hashes, untrusted or missing inputs, bad EGL/frame/state/terminal integrity, nonfinite predictions, missing artifact acknowledgements, process loss/stall, insufficient remaining approved wall time or spend, or an escalation beyond the approved scope. Reserve the final 15 minutes for preservation and teardown. Allow at most one explicitly budgeted infrastructure retry, identified separately and only if needed. Stop once all cases complete. Save partial data and classify errored, interrupted or unattempted cases separately from behavioural failures. Verify checksums and decode videos, check the hashes of used pretrained files and record the successful load check. No training checkpoints are produced. Retain outputs, logs and environment manifest, confirm teardown, then reconcile delayed billing.

## Transition after P1

Separate setup and reproduction checks from P2 exploration in the record's split and purpose fields. With owner approval, choose a bounded exploratory question from observed videos and traces. Use paired conditions and distinguish behaviour from explanatory hypotheses. Record prediction/actual mismatch, chunk execution, subgoal or recovery events only when they help explain an observed behaviour. The smoke tasks are development data. If a repeatable consequential limitation emerges, specify competing explanations, strongest practical conventional and learned baselines, a frozen intervention, resource envelope and failure criterion before P3. For P4 freeze method and an independent initial-condition manifest, predefine pairing/seeds, estimand, uncertainty and clustered evaluation unit, ablations and resource comparisons. Publish actual demonstrations and a measured technical report in P5 subject to rights and owner approval. These phases do not reopen earlier investigations or start a formal round.

## Independent review · 2026-12-12 · reviewed 2742df0

ChatGPT accepted SmolWAM + LIBERO conditionally. Richard supplied the actionable refinements for pre-P1. This revision accepts the findings and adopts on-demand GCP G2/L4 as conditional first choice. Thunder requires separate approval. GAWM is out of scope. The required aligned forecast, durable restore probe, provider delete guard and preserved attempt states are part of P1 acceptance. See the [pre-P1 handoff](../platforms/smolwam/README.md) for phase boundaries and remaining runtime checks.
