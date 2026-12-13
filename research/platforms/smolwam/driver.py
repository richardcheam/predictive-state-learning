"""Run one upstream smoke episode without replacing its controller."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import time


def validate_observation(obs):
    import numpy as np

    for camera in ("primary_image", "wrist_image"):
        frame = np.asarray(obs[camera])
        if frame.shape != (256, 256, 3) or frame.dtype != np.uint8 or frame.min() == frame.max():
            raise ValueError(f"Invalid frame: {camera}")
    state = np.asarray(obs["proprio"])
    if state.shape != (9,) or not np.isfinite(state).all():
        raise ValueError("Invalid proprioception")


def validate_prediction(actions, forecast=None):
    import numpy as np

    actions = np.asarray(actions)
    if (actions.shape != (16, 7) or not np.isfinite(actions).all()
            or not np.isin(actions[:, -1], (-1, 1)).all()):
        raise ValueError("Invalid action chunk")
    if forecast is not None and (tuple(forecast.shape) != (2, 16, 28, 28)
                                 or not bool(forecast.isfinite().all())):
        raise ValueError("Invalid forecast latents")


class Observer:
    """Observe exactly one policy call and one environment step per upstream call."""

    def __init__(self, policy, environment, horizon, forecast_queries, *, validate=False):
        self.validate = validate
        self.policy = policy
        self.environment = environment
        self.horizon = horizon
        self.forecast_queries = forecast_queries
        self.actions = []
        self.pending = []
        self.aligned = []
        self.calls = 0
        self.done = False

    def __getattr__(self, name):
        return getattr(self.environment, name)

    @property
    def last_timing(self):
        return self.policy.last_timing

    def predict_action(self, observation, instruction):
        self.calls += 1
        if self.validate:
            validate_observation(observation)
        if self.calls not in self.forecast_queries:
            actions = self.policy.predict_action(observation, instruction)
            if self.validate:
                validate_prediction(actions)
            return actions
        actions, forecast = self.policy.predict_action(observation, instruction, return_future=True)
        if self.validate:
            validate_prediction(actions, forecast)
            observation = {key: value.copy() for key, value in observation.items()}
        self.pending.append((self.calls, len(self.actions) + self.horizon, observation, forecast))
        return actions

    def step(self, action):
        transition = self.environment.step(action)
        self.actions.append(list(action))
        observation, _, self.done, _ = transition
        for item in self.pending[:]:
            if item[1] == len(self.actions):
                if self.validate:
                    from smolwam.envs.libero import policy_observation
                    endpoint = {key: value.copy() for key, value in policy_observation(observation).items()}
                    validate_observation(endpoint)
                else:
                    endpoint = observation
                self.aligned.append((*item, endpoint))
                self.pending.remove(item)
        return transition


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    with temp.open("w") as stream:
        json.dump(value, stream, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(path)


def run(args):
    import imageio.v2 as imageio
    import numpy as np
    import torch

    from smolwam import SmolWAM
    from smolwam.envs.libero import (
        NUM_STEPS_WAIT, TASK_MAX_STEPS, benchmark_suite, make_env,
        policy_observation, seed_everything,
    )
    from smolwam.eval_libero import SCREEN_TASKS, SEED, run_episode
    from smolwam.layout import CAMERAS, CHUNK
    from smolwam.preprocessing import preprocess_env_frame

    if args.p2_manifest:
        from p2_capture import verify_manifest

        write_json(args.out / "p2-manifest.json", verify_manifest(benchmark_suite("libero_10")))
        return
    if args.task not in SCREEN_TASKS.get(args.suite, []):
        raise ValueError("Case is outside the upstream smoke selection")
    if args.p2_control and (args.p2 or (args.suite, args.task, args.trial) != ("libero_10", 3, 0)):
        raise ValueError("P2 control is fixed to LIBERO-10 task 3, state 0")
    if args.trial and not args.p2:
        raise ValueError("Nonzero trial requires P2")
    seed_everything(SEED)
    suite = benchmark_suite(args.suite)
    task = suite.get_task(args.task)
    states = suite.get_task_init_states(args.task)
    from libero.libero import get_libero_path
    state_file = Path(get_libero_path("init_states")) / task.problem_folder / task.init_states_file
    with state_file.open("rb") as stream:
        state_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    if args.p2 or args.p2_control:
        from p2_capture import CASES, Capture, verify_states

        if (args.suite, args.task, args.trial) not in (*CASES, ("libero_10", 3, 0)):
            raise ValueError("Case is outside P2")
        selected_hash = verify_states(args.task, state_file, states)[args.trial]
    else:
        selected_hash = None
    from smolwam.hub import TEXT_CACHE_FILE, resolve_model_dir
    from smolwam.text import TextCache
    cache = TextCache.load(resolve_model_dir(args.model) / TEXT_CACHE_FILE)
    if task.language not in cache:
        raise RuntimeError("Instruction missing from the release text cache")

    load_start = time.monotonic()
    policy = SmolWAM.from_pretrained(args.model, device="cuda", dtype="bf16")
    load_seconds = time.monotonic() - load_start
    env, instruction = make_env(task)
    observed = Observer(policy, env, CHUNK, {1} if args.forecast else set(), validate=True)
    if args.p2:
        observed = Capture(policy, env, args.task, NUM_STEPS_WAIT, horizon=CHUNK)
    try:
        start = time.monotonic()
        success, steps, latencies, frames = run_episode(
            observed, observed, instruction, states[args.trial], TASK_MAX_STEPS[args.suite], record="step"
        )
        duration = time.monotonic() - start
        peak = torch.cuda.max_memory_allocated() / 2**30
        if not np.isfinite(observed.actions).all() or bool(env.check_success()) != success:
            raise RuntimeError("Action or terminal integrity failure")
        imageio.mimsave(args.out / "rollout.mp4", frames, fps=20)
        reader = imageio.get_reader(args.out / "rollout.mp4")
        try:
            if reader.get_data(0).shape != frames[0].shape or reader.get_data(len(frames) - 1).shape != frames[-1].shape:
                raise ValueError("Recorded video endpoints failed decode validation")
        finally:
            reader.close()
        if args.p2:
            observed.finish(args.out, frames, success)
        forecast_query = None
        if observed.aligned:
            forecast_query, _, current, forecast, actual = observed.aligned[0]
            decoded = policy.decode_future(forecast)
            grid = np.concatenate([
                np.concatenate([
                    preprocess_env_frame(current[f"{camera}_image"]),
                    decoded[f"{camera}_image"],
                    preprocess_env_frame(actual[f"{camera}_image"]),
                ], axis=1)
                for camera in CAMERAS
            ], axis=0)
            if grid.shape != (448, 672, 3) or grid.dtype != np.uint8:
                raise ValueError("Invalid forecast panel dimensions or dtype")
            for row in np.split(grid, 2):
                if any(tile.min() == tile.max() for tile in np.split(row, 3, axis=1)):
                    raise ValueError("Blank forecast panel")
            imageio.imwrite(args.out / "forecast-current_predicted_actual.png", grid)
        write_json(args.out / "episode.json", {
            "suite": args.suite, "task": args.task, "trial": args.trial, "seed": SEED,
            "state_sha256": state_hash,
            **({"selected_state_sha256": selected_hash} if selected_hash else {}), "instruction": instruction, "success": success,
            "termination": "success" if success else "step_limit",
            "steps_including_settle": steps, "actions": observed.actions[NUM_STEPS_WAIT:],
            "model_calls": observed.calls, "latencies_s": latencies,
            "duration_s": duration, "load_s": load_seconds, "peak_allocated_gib": peak,
            "forecast_query": forecast_query, "forecast_horizon": CHUNK if forecast_query else None,
            "forecast_status": (
                "aligned" if forecast_query else "endpoint_unavailable" if args.forecast else "not_requested"
            ),
        })
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--suite", required=True)
    parser.add_argument("--task", required=True, type=int)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--p2-control", action="store_true")
    parser.add_argument("--p2", action="store_true")
    parser.add_argument("--p2-manifest", action="store_true")
    parser.add_argument("--trial", type=int, default=0)
    parser.add_argument("--forecast", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    run(args)


if __name__ == "__main__":
    main()
