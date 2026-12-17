"""Recompute native goal streak and per-step force from private telemetry."""

import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation


def rotation(q):
    return Rotation.from_quat(np.roll(q, -1))


def placed(scene, goal, data):
    obj = data[goal["ref_obj"]]
    basket = data[goal["target"]]
    d = obj[:3] - basket[:3]
    xy = rotation(basket[3:]).inv().apply(d)[:2]
    low, high = scene["objects"][goal["target"]]["placement_xy_bounds"]
    if not (
        (xy > low).all() and (xy < high).all() and abs(d[2]) < goal["height_threshold"]
    ):
        return False
    for name in goal["unchanged_objects"]:
        region = scene["objects"][name]["initial_region"]
        pose = scene["regions"][region]["pose_range"]
        xyzrpy = [np.mean(pose[k]) for k in ("x", "y", "z", "roll", "pitch", "yaw")]
        if np.linalg.norm(data[name][:3] - xyzrpy[:3]) > goal["position_tolerance"]:
            return False
        reference = Rotation.from_euler("xyz", xyzrpy[3:])
        if (reference.inv() * rotation(data[name][3:])).magnitude() > goal[
            "orientation_tolerance"
        ]:
            return False
    return True


def forces(v):
    a, b = np.asarray(v).reshape(2, 3)
    common = min(abs(a[2]), abs(b[2]))
    total = a + b
    total[2] -= common * (np.sign(a[2]) + np.sign(b[2]))
    return (
        2 * common,
        np.linalg.norm(total),
        int(np.linalg.norm(a) + np.linalg.norm(b) > 1e-6),
    )


def audit(folder, config, task):
    raw = Path(config).read_bytes()
    if (
        hashlib.sha256(raw).hexdigest()
        != "2c2e12f16d2ec2f52a635d5e09522a5898d527f4a3da1a201e7b5d482d3c978c"
    ):
        raise ValueError("unexpected task definitions")
    suite = json.loads(raw)
    goal = suite["tasks"][task]["goals"][0]

    def event(i, name):
        with np.load(folder / f"{i:03d}-{name}.npz", allow_pickle=False) as archive:
            return dict(archive)

    if (
        task not in (0, 1)
        or event(0, "request")["prompt"] != suite["tasks"][task]["language_instruction"]
    ):
        raise ValueError("prompt")
    prev = event(0, "boundary")
    n = len(list(folder.glob("*-command.npz")))
    if not 1 <= n <= 300 or len(list(folder.glob("*-boundary.npz"))) != n + 1:
        raise ValueError("incomplete case")
    streak = 0
    rows = []
    for i in range(1, n + 1):
        command = event(i - 1, "command")
        if not np.array_equal(command["mapped"], command["executed"]):
            raise ValueError("command mismatch")
        b = event(i, "boundary")
        if b["sim_time"] <= prev["sim_time"]:
            raise ValueError("nonmonotone clock")
        terminal = b["terminal"] or b["truncated"]
        if not terminal:
            streak = streak + 1 if placed(suite["scene"], goal, b) else 0
            if streak != event(i, "score")["streak"]:
                raise ValueError(f"goal discrepancy at {i}")
        if (terminal or streak == 8 or i == 300) != (i == n):
            raise ValueError("termination discrepancy")
        squeeze, applied, contact = forces(b["gripper_net_force"])
        rows.append(
            dict(
                step=i,
                time_s=float(b["sim_time"]),
                squeeze_N=squeeze,
                applied_N=applied,
                pad_contact=contact,
                height_m=b["target_object_1"][2],
                streak=streak,
            )
        )
        prev = b
    return rows


if __name__ == "__main__":
    import sys

    rows = audit(Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]))
    w = csv.DictWriter(sys.stdout, fieldnames=rows[0])
    w.writeheader()
    w.writerows(rows)
