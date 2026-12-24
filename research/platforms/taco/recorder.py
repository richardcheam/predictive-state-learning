"""Private Taco capture. Copy only, with exclusive per-event files."""

import hashlib
import os
from pathlib import Path
import time
import numpy as np


def array(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    a = np.asarray(value)
    if a.dtype.kind not in "biufU" or (
        a.dtype.kind != "U" and not np.isfinite(a).all()
    ):
        raise ValueError("Invalid trace data")
    return a.copy()


def save(kind, step, **data):
    if not 0 <= step <= 300:
        raise ValueError("command budget")
    root = Path(os.environ["TACO_CAPTURE"])
    dest = root / f"{step:03d}-{kind}.npz"
    tmp = dest.with_suffix(".partial")
    with tmp.open("xb") as f:
        np.savez(
            f,
            monotonic_ns=time.monotonic_ns(),
            **{k: array(v) for k, v in data.items()},
        )
    os.link(tmp, dest)
    tmp.unlink()


def request(step, element):
    if (
        "TACO_EXPECTED_PROMPT" in os.environ
        and element["prompt"] != os.environ["TACO_EXPECTED_PROMPT"]
    ):
        raise ValueError("unexpected task prompt")
    state = array(element["state"])
    markers = array(element["tactile_marker_motion"])
    if markers.shape != (9, 440, 2) or state.shape != (7,):
        raise ValueError("unexpected policy input")
    views = {}
    for key in ("image", "wrist_image"):
        rgb = array(element[key])
        if (
            rgb.ndim != 3
            or rgb.shape[-1] != 3
            or rgb.dtype != np.uint8
            or rgb.max() == rgb.min()
        ):
            raise ValueError("invalid view")
        views[key] = rgb
    save(
        "request", step, state=state, markers=markers, prompt=element["prompt"], **views
    )
    return time.monotonic_ns()


def response(step, started, actions):
    if actions.shape != (50, 13):
        raise ValueError("unexpected RPC shape")
    save("response", step, actions=actions, latency_ns=time.monotonic_ns() - started)


def before(step, generation, fused, mapped, executed):
    if step >= 300 or any(array(a).shape != (13,) for a in (fused, mapped, executed)):
        raise ValueError("command contract")
    save(
        "command",
        step,
        generation=generation,
        fused=fused,
        mapped=mapped,
        executed=executed,
    )


def boundary(step, env, obs, poses, terminal=False, truncated=False):
    if not all(f"target_object_{i}" in poses for i in range(1, 5)):
        raise ValueError("missing object poses")
    p = obs["policy"]
    data = {
        name: p[name][0]
        for name in (
            "eef_pose",
            "gripper_pos",
            "gripper_net_force",
            "gripper_marker_motion",
            "arm_joint_pos",
        )
    }
    for key, pose in poses.items():
        data[key] = np.r_[pose["pos"], pose["quat_wxyz"]]
    save(
        "boundary",
        step,
        sim_time=env.unwrapped.sim.current_time,
        terminal=bool(terminal),
        truncated=bool(truncated),
        **data,
    )


def patch(source, *, nonstepping=False):
    if (
        hashlib.sha256(source).hexdigest()
        != "2a68a06433890c3a288d3fd547a9e0b8b409c36267e0876b925cffdd84b140f5"
    ):
        raise ValueError("wrong Taco source")
    lines = source.decode().splitlines(keepends=True)
    # Pinned source. Preserve every original line and control branch.
    hooks = {
        19: "import recorder as trace",
        261: "started_ns = trace.request(step, element)",
        263: "trace.response(step, started_ns, actions)",
        302: 'trace.save("admission", self._chunk_id, observation=obs_step, decision=step, accepted=admitted)',
        2266: "trace.boundary(0, env, obs, snapshot_task_object_poses(env))",
        2283: "trace_fused = action_chunk[0].copy()",
        2404: "trace.before(total_steps_taken, async_policy._pending_generation, trace_fused, mapped_step, action[i])",
        2405: "trace.boundary(total_steps_taken+1, env, obs, snapshot_task_object_poses(env), terminated[0], truncated[0])",
        2676: 'trace.save("score", total_steps_taken, streak=success_step_count)',
        2680: 'trace.save("score", total_steps_taken, streak=0)',
    }
    if nonstepping:
        hooks[2265] = """if trace.os.environ.get("TACO_NONSTEPPING") == "1":
                trace.boundary(0, env, obs, snapshot_task_object_poses(env))
                element, _ = build_observation(first_observation=True)
                started = trace.request(0, element)
                trace.response(0, started, np.asarray(client.infer(element)["actions"]))
                return"""
    for i, stmt in sorted(hooks.items(), reverse=True):
        line = lines[i - 1]
        lines.insert(i - 1, line[: len(line) - len(line.lstrip())] + stmt + "\n")
    result = "".join(lines)
    compile(result, "instrumented.py", "exec")
    return result


if __name__ == "__main__":
    import sys

    with Path(sys.argv[2]).open("x") as f:
        f.write(
            patch(
                Path(sys.argv[1]).read_bytes(),
                nonstepping=os.environ.get("TACO_NONSTEPPING") == "1",
            )
        )
