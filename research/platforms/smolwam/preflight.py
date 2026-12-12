"""Validate staged inputs and one model query before any counted episode."""

from pathlib import Path
import runpy

import torch

from driver import validate_observation, validate_prediction
from smolwam import SmolWAM
from smolwam.envs.libero import (
    NUM_STEPS_WAIT, benchmark_suite, dummy_action, make_env, policy_observation,
)
from smolwam.eval_libero import SCREEN_TASKS


def main():
    assets = Path.home() / ".cache/libero/assets"
    required = ("articulated_objects", "stable_scanned_objects", "turbosquid_objects",
                "stable_hope_objects", "scenes")
    if any(not (assets / key).is_dir() for key in required):
        raise RuntimeError("Missing pinned LIBERO asset directories")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA bf16 unavailable")
    model = SmolWAM.from_pretrained("/inputs/model", device="cuda", dtype="bf16")
    for name, ids in SCREEN_TASKS.items():
        suite = benchmark_suite(name)
        for task_id in ids:
            if suite.get_task(task_id).language not in model.text_cache:
                raise RuntimeError(f"Text cache miss: {name}/{task_id}")
    suite = benchmark_suite("libero_spatial")
    env, instruction = make_env(suite.get_task(0))
    try:
        env.reset()
        obs = env.set_init_state(suite.get_task_init_states(0)[0])
        for _ in range(NUM_STEPS_WAIT):
            obs, _, _, _ = env.step(dummy_action())
        if env.check_success():
            raise RuntimeError("Preflight initial task already successful")
        observation = policy_observation(obs)
        validate_observation(observation)
        actions, future = model.predict_action(observation, instruction, return_future=True)
        validate_prediction(actions, future)
        import imageio.v2 as imageio
        for key in ("primary_image", "wrist_image"):
            imageio.imwrite(f"/out/{key}.png", observation[key])
    finally:
        env.close()
    # The bundled sample is additional evidence, distinct from the aligned rollout panel.
    import sys
    sys.path.insert(0, "/opt/smolwam/examples")
    sys.argv = ["world_model.py", "--model", "/inputs/model", "--device", "cuda",
                "--dtype", "bf16", "--out", "/out/sample_forecast.png"]
    runpy.run_path("/opt/smolwam/examples/world_model.py", run_name="__main__")


if __name__ == "__main__":
    main()
