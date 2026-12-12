"""Run one upstream smoke episode without replacing its controller."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import time


class Observer:
    """Observe exactly one policy call and one environment step per upstream call."""

    def __init__(self, policy, environment, horizon, forecast_queries):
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
        if self.calls not in self.forecast_queries:
            return self.policy.predict_action(observation, instruction)
        actions, forecast = self.policy.predict_action(observation, instruction, return_future=True)
        self.pending.append((self.calls, len(self.actions) + self.horizon, observation, forecast))
        return actions

    def step(self, action):
        transition = self.environment.step(action)
        self.actions.append(list(action))
        observation, _, self.done, _ = transition
        for item in self.pending[:]:
            if item[1] == len(self.actions):
                self.aligned.append((*item, observation))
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

    if args.task not in SCREEN_TASKS.get(args.suite, []):
        raise ValueError("Case is outside the upstream smoke selection")
    seed_everything(SEED)
    suite = benchmark_suite(args.suite)
    task = suite.get_task(args.task)
    states = suite.get_task_init_states(args.task)
    from libero.libero import get_libero_path
    state_file = Path(get_libero_path("init_states")) / task.problem_folder / task.init_states_file
    with state_file.open("rb") as stream:
        state_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    from smolwam.hub import TEXT_CACHE_FILE, resolve_model_dir
    from smolwam.text import TextCache
    cache = TextCache.load(resolve_model_dir(args.model) / TEXT_CACHE_FILE)
    if task.language not in cache:
        raise RuntimeError("Instruction missing from the release text cache")

    load_start = time.monotonic()
    policy = SmolWAM.from_pretrained(args.model, device="cuda", dtype="bf16")
    load_seconds = time.monotonic() - load_start
    env, instruction = make_env(task)
    observed = Observer(policy, env, CHUNK, {1} if args.forecast else set())
    try:
        start = time.monotonic()
        success, steps, latencies, frames = run_episode(
            observed, observed, instruction, states[0], TASK_MAX_STEPS[args.suite], record="step"
        )
        duration = time.monotonic() - start
        peak = torch.cuda.max_memory_allocated() / 2**30
        if not np.isfinite(observed.actions).all() or bool(env.check_success()) != success:
            raise RuntimeError("Action or terminal integrity failure")
        imageio.mimsave(args.out / "rollout.mp4", frames, fps=20)
        forecast_query = None
        if observed.aligned:
            forecast_query, _, current, forecast, actual = observed.aligned[0]
            actual = policy_observation(actual)
            decoded = policy.decode_future(forecast)
            grid = np.concatenate([
                np.concatenate([
                    preprocess_env_frame(current[f"{camera}_image"]),
                    decoded[f"{camera}_image"],
                    preprocess_env_frame(actual[f"{camera}_image"]),
                ], axis=1)
                for camera in CAMERAS
            ], axis=0)
            imageio.imwrite(args.out / "forecast-current_predicted_actual.png", grid)
        write_json(args.out / "episode.json", {
            "suite": args.suite, "task": args.task, "trial": 0, "seed": SEED,
            "state_sha256": state_hash, "instruction": instruction, "success": success,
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
    parser.add_argument("--forecast", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    run(args)


if __name__ == "__main__":
    main()
