"""Fresh-process Q1 instrumentation, loaded only after Isaac Gym."""

import json
from pathlib import Path
import numpy as np
import torch
from q1 import PASSES, digest, feedback, load


def exact(saved, current, step):
    diff = [
        k
        for k in sorted(saved.keys() | current.keys())
        if saved.get(k) != current.get(k)
    ]
    if diff:
        raise ValueError(f"Exact replay mismatch at {step}: {diff}")


def controller_gains(cfg, cpu):
    """Preserve inactive channels explicitly under task_space_impedance."""
    inactive = {"joint_prop_gains", "joint_deriv_gains", "wrench_prop_gains"}
    result = {}
    for key in inactive:
        assert cfg[key] is None, key
        result[key + "_is_none"] = np.asarray(True)
    for group, width in (("task", 6), ("gripper", 2)):
        for mode in ("prop", "deriv"):
            key = f"{group}_{mode}_gains"
            array = cpu(cfg[key])
            assert array.shape == (4, width), key
            digest(array)
            result[key] = array
    assert {k for k in cfg if "gains" in k} == inactive | {
        k for k in result if k.endswith("_gains")
    }
    return result


class Replay:
    def __init__(self, arm, out):
        assert arm in PASSES
        self.arm, self.out = arm, out
        self.plan = json.loads(Path("/code/bank.json").read_text())
        self.bank = load("/code/bank.npz")
        exact(
            self.plan["hashes"],
            {k: digest(x) for k, x in self.bank.items()},
            "manifest",
        )
        self.reference = Path("/reference")
        self.duplicate = arm in ("aa", "bb")

    def ticks(self, task, label):
        count = task.gym.get_frame_count(task.sim)
        print("physics frame", label, count, flush=True)
        return count

    def audit(self, task, step, vals, sensors, frame, depth):
        cfg = task.cfg_task
        assert (
            list(cfg.rl.pos_action_scale) == [0.01] * 3
            and list(cfg.rl.rot_action_scale) == [0.05] * 3
        )
        assert cfg.rl.clamp_rot and cfg.rl.clamp_rot_thresh == 1e-6
        assert (
            cfg.ctrl.ctrl_type == "task_space_impedance"
            and cfg.env.franka_close_gripper_width == 0.001
        )
        assert cfg.env.use_physx_gripper_control and not cfg.env.sim_dt_noise
        assert (task.progress_buf < task.max_episode_length - 1).all()

        def cpu(t):
            return t.detach().cpu().numpy() if torch.is_tensor(t) else np.asarray(t)

        extra = {
            k: cpu(getattr(task, k))
            for k in (
                "root_state",
                "body_state",
                "contact_force_net",
                "contact_force_pairwise",
                "dof_force",
                "ctrl_target_fingertip_midpoint_pos",
                "ctrl_target_fingertip_midpoint_quat",
                "ctrl_target_gripper_dof_pos",
                "ctrl_target_dof_pos",
                "prev_actions",
                "_actions",
                "progress_buf",
                "reset_buf",
                "socket_obs_noise",
            )
        }
        extra.update(controller_gains(task.cfg_ctrl, cpu))
        for k, v in vars(task).items():
            if torch.is_tensor(v) and any(
                t in k for t in ("sdf", "tactile", "ctrl_target", "torque")
            ):
                extra[k] = cpu(v)
        extra.update(
            device_rng=cpu(torch.cuda.get_rng_state()),
            host_rng=cpu(torch.get_rng_state()),
            frame_count=self.ticks(task, step),
            front=frame,
        )
        np.savez(self.out / f"audit{step:02}.npz", **extra)
        observed = {k: digest(v) for k, v in {**vals, **sensors}.items()}
        record = {**observed, **{k: digest(v) for k, v in extra.items()}}
        if step == 0:
            record["depth"] = digest(depth)
        name = f"hash{step:02}.json"
        (self.out / name).write_text(json.dumps(record, sort_keys=True))
        if step <= 24:
            expected = self.plan["prefix"][str(step)].copy()
            if step == 0:
                expected["depth"] = self.plan["hashes"]["depth"]
                observed["depth"] = record["depth"]
            exact(expected, observed, step)
        if self.arm != "a" and (step <= 24 or self.duplicate):
            exact(json.loads((self.reference / name).read_text()), record, step)

    def command(self, step, vals, data):
        if self.arm == "guard":
            return feedback(vals, data)
        return self.bank["menu"][:, "abcd".index(self.arm[0]), step - 24].copy()

    def prefix(self, step, cmd, trace):
        exact(
            {
                "command": digest(self.bank["commands"][step]),
                "goal": self.plan["hashes"]["goal"],
            },
            {"command": digest(cmd), "goal": digest(trace["goal"])},
            step,
        )

    def encode(self, planner, obs, prepare, convert):
        batch = {k: convert(v, "cuda") for k, v in prepare(obs, True).items()}
        with torch.no_grad():
            z = planner.model.encode(batch)[:, -1]
            assert (
                z.shape == (4, 576)
                and z.dtype == torch.float32
                and torch.isfinite(z).all()
            )
            score = (
                (z - torch.from_numpy(self.bank["goal"]).to("cuda")).square().sum(-1)
            )
        result = dict(embedding=z.cpu().numpy(), observed=score.cpu().numpy())
        np.savez(self.out / "endpoint.npz", **result)
        if self.duplicate:
            ref = load(self.reference / "endpoint.npz")
            exact(
                {k: digest(v) for k, v in ref.items()},
                {k: digest(v) for k, v in result.items()},
                "endpoint",
            )
