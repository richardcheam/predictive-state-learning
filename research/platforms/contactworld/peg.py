"""One private offline process per four-lane arm. Only the supervisor can release evaluation."""

import json
import hashlib
from pathlib import Path
import pickle
import sys
import time
from types import SimpleNamespace
from collections import defaultdict

import eval_planner as ev  # loads Isaac Gym before torch
import imageio.v2 as video
import numpy as np
import torch
import psutil
from planner_utils import (
    PlannerConfig,
    build_model,
    BatchedCEMPlanner,
    _numpy_obs_to_tensor,
    init_history_buffers,
)
from capture import query

PC = "pointcloud"
FF = "tactile_force_field_right"
STARTS = [[68, 5495, 5519], [118, 9257, 9281], [137, 10589, 10613], [7, 546, 570]]
OUT = Path("/out")


class Lookup(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in {
            ("numpy.core.multiarray", "_reconstruct"),
            ("numpy.core.multiarray", "scalar"),
            ("numpy", "dtype"),
            ("numpy", "ndarray"),
        }:
            return super().find_class(module, name)
        raise ValueError((module, name))


def load_table(self, path):
    with open(path, "rb") as f:
        assert hashlib.sha256(f.read()).hexdigest() == (
            "9975a5cd5be36b966ccd2d4384235033fdd6b26f0af4794a18b72d1d30bba1a9"
        )
        f.seek(0)
        data = Lookup(f).load()
    self.NUM_BINS = data["NUM_BINS"]
    self.Y_ANGVEL_RANGE = data["Y_ANGVEL_RANGE"]
    self.lookup_bins = data["lookup_bins"]
    self.y_angvel_to_vtworld = defaultdict(list, data["y_angvel_to_vtworld"])


def memory(label):
    free, total = torch.cuda.mem_get_info()
    vm = psutil.virtual_memory()
    print(
        json.dumps(
            dict(
                stage=label,
                free=free,
                total=total,
                ram=vm.available,
                process=psutil.Process().memory_info().rss,
                allocated=torch.cuda.max_memory_allocated(),
                reserved=torch.cuda.max_memory_reserved(),
            )
        ),
        flush=True,
    )
    if min(free / total, vm.available / vm.total) < 0.20:
        raise MemoryError(label)


def physics(task, label):
    params = task.gym.get_sim_params(task.sim)
    assert params.use_gpu_pipeline and params.physx.use_gpu and task.plug_pos.is_cuda
    assert task.physics_engine == ev.isaacgym.gymapi.SIM_PHYSX
    flags = {}
    for actor in ["plug", "franka", "socket"]:
        flags[actor] = [
            [
                int(p.flags)
                for p in task.gym.get_actor_rigid_body_properties(
                    env, getattr(task, actor + "_actor_id_env")
                )
            ]
            for env in task.env_ptrs
        ]
    print(
        json.dumps(
            dict(
                stage=label,
                gravity=[params.gravity.x, params.gravity.y, params.gravity.z],
                flags=flags,
                dt=params.dt,
                gpu_physx=True,
            )
        ),
        flush=True,
    )
    memory(label)


def model_for(ff, data):
    cfg = PlannerConfig(
        vision_key=PC,
        vision_type="pc",
        pc_in_channels=6,
        candidates=100,
        use_tactile=ff,
        reg_on_vision_only=ff,
        tactile_dim=64 if ff else 512,
    )
    model = build_model(cfg)
    # Private input is a numeric-only export previously checked against the pinned model.
    with np.load("/inputs/" + ("ff" if ff else "pc") + ".npz", allow_pickle=False) as z:
        state = {k: torch.from_numpy(z[k]) for k in z.files}
    expected = model.state_dict()
    assert all(
        v.dtype == expected[k].dtype and torch.isfinite(v).all()
        for k, v in state.items()
    )
    model.load_state_dict(state, strict=True)
    model = model.to("cuda").eval().requires_grad_(False)
    memory("model")
    a = data["action"]
    assert a.shape == (11728, 6)
    return BatchedCEMPlanner(
        model,
        cfg,
        device="cuda",
        action_mean=a.mean(0).astype("f"),
        action_std=(a.std(0) + 1e-6).astype("f"),
    )


def pose(obs, data, task):
    assert task.cfg_task.env.task_type == "insertion"
    assert abs(task.cfg_task.rl.close_error_thresh - 0.0079916) < 1e-9
    d = torch.norm(task.keypoints_socket - task.keypoints_plug, dim=-1)
    assert d.shape == (4, 4)
    native = task._check_success().bool()
    assert torch.equal(d.mean(-1) < 0.0079916, native)
    vals = [
        obs["plug_pos"],
        obs["plug_quat"],
        data["goal_plug_pos"],
        data["goal_plug_quat"],
        obs["ee_pos"],
        obs["ee_quat"],
        data["goal_ee_pos"],
        data["goal_ee_quat"],
    ]
    assert all(np.isfinite(v).all() for v in vals)
    for q in vals[1::2]:
        np.testing.assert_allclose(np.linalg.norm(q, axis=1), 1, atol=1e-3)
    metrics = ev.end_pose_metrics_joint(*vals, 0.01, 15.0, 0.01, 15.0)
    return dict(metrics, keypoints=d.cpu().numpy(), insertion=native.cpu().numpy())


def inputs(obs, ff):
    return init_history_buffers(obs, 1, PC, ff, FF)


def check_match(start, reference):
    with np.load(reference, allow_pickle=False) as baseline:
        for actor in ("plug", "ee"):
            p, q = actor + "_pos", actor + "_quat"
            if (
                np.max(np.linalg.norm(start[p] - baseline[p], axis=-1)) >= 0.001
                or np.max(ev.np_quat_angle_deg(start[q], baseline[q])) >= 1
            ):
                raise ValueError("Unmatched start")
        for k in ("success", "insertion"):
            np.testing.assert_array_equal(start[k], baseline[k])


def run(arm):
    replay = None
    if arm.startswith("q1-"):
        from q1_replay import Replay

        replay = Replay(arm[3:], OUT)
        arm = "ff"
    if arm not in ("preflight", "ff", "pc", "zero"):
        raise ValueError(arm)
    preflight = arm == "preflight"
    ff = arm in ("ff", "preflight")
    assert (
        __debug__
        and torch.cuda.device_count() == 1
        and "L4" in torch.cuda.get_device_name()
    )
    print(torch.__version__, torch.version.cuda, torch.cuda.get_device_properties(0))
    data = dict(np.load("/inputs/rows.npz", allow_pickle=False))
    assert data["selection"].tolist() == STARTS
    data["init_socket_pos"] = data["init_socket_pos_gt"]
    data[PC], data[FF] = data["goal_" + PC], data["goal_" + FF]
    np.random.seed(42)
    torch.manual_seed(42)
    planner = None if arm == "zero" else model_for(ff, data)
    args = SimpleNamespace(
        isaacgym_cfg_name="isaacgym_config_peg",
        num_envs=4,
        vision_type="pc",
        vision_key=PC,
        use_tactile=ff,
        tactile_key=FF,
    )
    goal = ev.build_goal_info_numpy(data, args)
    ini = time.monotonic()
    from isaacgymenvs.tacsl_sensors.tacsl_sensors import TactileFieldSensor

    TactileFieldSensor.load_vt_lookup_table = load_table
    env = ev.make_env(args)
    task = env.envs
    physics(task, "created")
    env.seed(ev.safe_env_seed(42))
    if replay:
        replay.ticks(task, "created")
    env.reset()
    if replay:
        replay.ticks(task, "reset")
    physics(task, "reset")
    ev.reset_env_to_dataset_state(env, data)
    physics(task, "restore")
    assert task.sdf_tool == "physx"
    if replay:
        replay.ticks(task, "restored")
    depth = []
    camera = task.get_camera_image_tensors_dict

    def audit_camera(*a, **kw):
        result = camera(*a, **kw)
        if "front_depth" in result and not depth:
            depth.append(result["front_depth"].detach().cpu().numpy().copy())
        return result

    task.get_camera_image_tensors_dict = audit_camera
    previous = np.zeros((4, 6), dtype=np.float32)
    obs, _, _, _ = env.step(previous)
    physics(task, "settled")
    timing = dict(setup=time.monotonic() - ini, plan=[], step=[])
    frames = []
    for step in range(2 if preflight else 31):
        values = {k: env.render_cache[k].copy() for k in (FF, PC, "front")}
        assert values[FF].shape == (4, 3, 10, 14) and values[PC].shape == (4, 1024, 6)
        assert all(np.isfinite(a).all() for a in values.values())
        frames.append(np.stack([ev._to_hwc_rgb(v) for v in values.pop("front")]))
        assert all(np.ptp(x) > 0 for x in frames[-1])
        assert all(np.ptp(x[:, 2]) > 0 for x in values[PC])
        vals = dict(
            pose(obs, data, task),
            **{
                k: obs[k]
                for k in (
                    "plug_pos",
                    "plug_quat",
                    "ee_pos",
                    "ee_quat",
                    "dof_pos",
                    "dof_vel",
                    "socket_pos_gt",
                    "socket_quat",
                )
            },
        )
        if step == 0:
            assert depth and np.isfinite(depth[0]).all() and np.ptp(depth[0]) > 0
            np.save(OUT / "depth.npy", depth[0])
            if arm in ("pc", "zero"):
                check_match(vals, "/reference/pose00.npz")
        np.savez(OUT / f"pose{step:02}.npz", **vals)
        np.savez(OUT / f"sensors{step:02}.npz", **values)
        if replay:
            replay.audit(task, step, vals, values, frames[-1], depth[0])
        if step == (1 if preflight else 30):
            break
        t0 = time.monotonic()
        command = np.zeros_like(previous)
        trace = None
        if replay and step >= 24:
            command = replay.command(step, vals, data)
        elif planner and (not preflight or step == 0):
            command, trace = query(planner, inputs(obs, ff), goal, previous)
            timing["plan"].append(time.monotonic() - t0)
            memory("plan")
        if replay:
            assert (
                command.shape == (4, 6)
                and np.isfinite(command).all()
                and abs(command).max() <= 1
            )
            if step < 24:
                replay.prefix(step, command, trace)
            print("dispatch", step, flush=True)
        before = task.progress_buf.clone()
        t0 = time.monotonic()
        obs, _, _, _ = env.step(command.copy())
        torch.cuda.synchronize()
        timing["step"].append(time.monotonic() - t0)
        assert torch.equal(task.progress_buf, before + 1)
        np.testing.assert_array_equal(task._actions.cpu().numpy(), command)
        previous = command.copy()
        np.save(OUT / f"command{step:02}.npy", command)
        if trace is not None:
            with torch.no_grad():
                enc = planner.model.encode(
                    {
                        k: _numpy_obs_to_tensor(v, "cuda")
                        for k, v in inputs(obs, ff).items()
                    }
                )[:, -1]
            assert torch.isfinite(enc).all()
            np.savez(
                OUT / f"plan{step:02}.npz", observed_next=enc.cpu().numpy(), **trace
            )
        print("completed", arm, step + 1, flush=True)
    if replay:
        replay.encode(planner, obs, inputs, _numpy_obs_to_tensor)
    if preflight:
        fields = np.stack([np.load(OUT / f"sensors{i:02}.npz")[FF] for i in range(2)])
        assert (
            np.any(fields[:, :, 0] != 0)
            and np.ptp(fields) > 0
            and np.any(np.diff(fields, axis=0))
        )
    for lane in range(4):
        video.mimwrite(
            str(OUT / f"lane{lane}.mp4"),
            [f[lane] for f in frames],
            fps=10,
            codec="libx264",
        )
    timing["elapsed"] = time.monotonic() - ini
    memory("done")
    (OUT / "timing.json").write_text(json.dumps(timing))


if __name__ == "__main__":
    run(sys.argv[1])
