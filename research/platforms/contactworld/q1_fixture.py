"""Private CPU serialization regression. No simulator, checkpoints or inference."""

import json
import pickletools
import shutil
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
import torch

from q1 import PASSES, load, digest
from q1_replay import Replay, controller_gains
from q1_restore import verify
from q1_result import main


def exercise(first, ff, goals, root):
    initial = first / "a"
    data = load(goals)
    bank = load(first / "bank.npz")
    shutil.copy(first / "bank.json", root)
    config = json.loads((root / "bank.json").read_text())
    fields, gains = {}, {}
    inactive = {"joint_prop_gains", "joint_deriv_gains", "wrench_prop_gains"}
    with np.load(initial / "audit00.npz", allow_pickle=False) as archive:
        for k in archive:
            if k in inactive:
                # Inspect scalar-None record without executing its pickle.
                raw = archive.zip.read(k + ".npy")
                assert raw[:8] == b"\x93NUMPY\x01\x00" and b"'shape': ()" in raw[:128]
                assert [op.name for op, _, _ in pickletools.genops(raw[128:])][-8:] == [
                    "EMPTY_LIST",
                    "BINPUT",
                    "NONE",
                    "APPEND",
                    "TUPLE",
                    "BINPUT",
                    "BUILD",
                    "STOP",
                ]
                gains[k] = None
            elif "gains" in k:
                gains[k] = archive[k]
            else:
                fields[k] = archive[k]
    for key in gains:
        try:
            controller_gains({k: v for k, v in gains.items() if k != key}, np.asarray)
        except (KeyError, AssertionError):
            continue
        raise AssertionError(key)
    front = fields.pop("front")
    ticks = fields.pop("frame_count")
    rng = [torch.from_numpy(fields.pop(k)) for k in ("device_rng", "host_rng")]
    task = NS(**{k: torch.from_numpy(v) for k, v in fields.items()})
    task.cfg_ctrl = gains
    task.cfg_task = NS(
        ctrl=NS(ctrl_type="task_space_impedance"),
        env=NS(
            franka_close_gripper_width=0.001,
            use_physx_gripper_control=True,
            sim_dt_noise=0,
        ),
        rl=NS(
            pos_action_scale=[0.01] * 3,
            rot_action_scale=[0.05] * 3,
            clamp_rot=True,
            clamp_rot_thresh=1e-6,
        ),
    )
    task.max_episode_length = 10000
    task.sim = None
    task.gym = NS(get_frame_count=lambda _: int(ticks))
    depth = np.load(initial / "depth.npy")
    with (
        patch("torch.cuda.get_rng_state", return_value=rng[0]),
        patch("torch.get_rng_state", return_value=rng[1]),
        patch.object(torch.Tensor, "to", lambda x, *args, **kwargs: x),
    ):
        for arm in PASSES:
            out = root / arm
            out.mkdir()
            r = Replay.__new__(Replay)
            r.arm, r.out, r.bank, r.plan = arm, out, bank, config
            r.duplicate = arm in ("aa", "bb")
            r.reference = root / ("b" if arm == "bb" else "a")
            for f in [*(ff.glob("lane*.mp4")), initial / "depth.npy"]:
                (out / f.name).symlink_to(f.resolve())
            for t in range(31):
                for name in ("pose", "sensors"):
                    f = (initial if not t else ff) / f"{name}{t:02}.npz"
                    (out / f.name).symlink_to(f.resolve())
                x = load(out / f"pose{t:02}.npz")
                y = load(out / f"sensors{t:02}.npz")
                r.audit(task, t, x, y, front, depth)
                if not t:
                    recovered = load(out / "audit00.npz")
                    assert all(
                        digest(recovered[k]) == digest(v) for k, v in fields.items()
                    )
                if t < 24:
                    f = ff / f"plan{t:02}.npz"
                    (out / f.name).symlink_to(f.resolve())
                    cmd = np.load(ff / f"command{t:02}.npy")
                    r.prefix(t, cmd, load(f))
                elif t < 30:
                    cmd = r.command(t, x, data)
                else:
                    break
                np.save(out / f"command{t:02}.npy", cmd)
            enc = torch.from_numpy(load(ff / "plan29.npz")["observed_next"])
            r.encode(
                NS(model=NS(encode=lambda z: z["mock"][:, None])),
                {},
                lambda *_: {"mock": enc},
                lambda x, _: x,
            )
            verify(root, arm, bank, config)
    main(root, goals)
    result = json.loads((root / "result.json").read_text())
    assert not result["gates"]["headroom"] and np.asarray(result["D"]).shape == (4, 4)
    print("Fixture only. Seven synthetic passes with tied outcomes verified.")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as scratch:
        exercise(*map(Path, sys.argv[1:]), Path(scratch))
