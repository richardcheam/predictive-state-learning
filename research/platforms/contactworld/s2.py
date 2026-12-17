"""Offline diagnostic. From a new private sibling of evidence-capture run python /path/to/s2.py."""

import csv
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path("../evidence-capture")
arms = ("ff", "pc", "zero")
ids = (68, 118, 137, 7)
colors = ("#087c72", "#c15617", "#626783")
rows, series = [], {}


def read(f):
    with np.load(f, allow_pickle=False) as z:
        return dict(z)


def stack(d, kind):
    records = [read(f) for f in sorted(d.glob(kind + "*.npz"))]
    assert len(records) == 31
    return {k: np.stack([r[k] for r in records]) for k in records[0]}


def norm(x):
    return np.linalg.norm(x, axis=-1)


for a in arms:
    d = root / a
    p = stack(d, "pose")
    s = stack(d, "sensors")
    xyz = s["pointcloud"][..., :3]
    field = s["tactile_force_field_right"]
    delta = (p["plug_pos"] - p["socket_pos_gt"]) * 1000
    dist = p["keypoints"].mean(-1) * 1000
    assert np.array_equal(dist < 7.9916, p["insertion"])
    np.testing.assert_array_equal(
        p["success"],
        (p["plug_pos_err"] < 0.01)
        & (p["ee_pos_err"] < 0.01)
        & (p["plug_quat_err_deg"] < 15)
        & (p["ee_quat_err_deg"] < 15),
    )
    metrics = {
        "mm": dist,
        "xy": norm(delta[..., :2]),
        "height": delta[..., 2],
        "peg": p["plug_pos_err"] * 1000,
        "deg": p["plug_quat_err_deg"],
        "hand": p["ee_pos_err"] * 1000,
        "hand_deg": p["ee_quat_err_deg"],
        "gap": norm(p["plug_pos"] - p["ee_pos"]) * 1000,
        "field": np.sqrt(np.mean(field**2, axis=(2, 3, 4))),
        "cloud_z": np.median(xyz[..., 2], axis=2),
        "joint": p["success"],
        "insert": p["insertion"],
    }
    series[a] = metrics
    prev = None
    for t in range(31):
        cmd = None if not t else np.load(d / f"command{t - 1:02}.npy")
        if a != "zero" and t:
            z = read(d / f"plan{t - 1:02}.npz")
            c = z["candidates"]
            costs = z["costs"]
            np.testing.assert_allclose(
                z["smooth"] + z["magnitude"] + z["terminal"],
                costs,
                rtol=1e-5,
                atol=1e-6,
            )
            obs = z["observed_next"]
            pred = z["forecast"][:, 0]
            idx = np.arange(4), z["elite"][-1, :, 0]
            np.testing.assert_array_equal(c[-1][idx][:, 0], cmd)
            np.testing.assert_array_equal(costs[-1][idx], costs[-1].min(1))
            for k, arr in [
                ("smooth", np.diff(c, axis=3) ** 2 * 0.05),
                ("magnitude", c**2 * 0.01),
            ]:
                np.testing.assert_allclose(arr.mean((3, 4)), z[k], atol=1e-7)
        for j, e in enumerate(ids):
            r = dict(
                arm=a, episode=e, boundary=t, **{k: v[t, j] for k, v in metrics.items()}
            )
            if t:
                r.update(
                    progress=dist[t - 1, j] - dist[t, j],
                    initial=dist[t - 1, j],
                    command=norm(cmd[j]),
                )
            if t and a != "zero":
                r.update(
                    error=norm(obs[j] - pred[j]),
                    persistence=norm(obs[j] - prev[j]) if t > 1 else np.nan,
                    goal_error=norm(obs[j] - z["goal"][j]),
                    forecast_goal=norm(pred[j] - z["goal"][j]),
                    rank_flip=int(z["terminal"][-1, j].argmin() != idx[1][j]),
                )
                for k in ("smooth", "magnitude", "terminal", "costs"):
                    r[k] = z[k][-1][idx][j]
                for i in range(4):
                    pool = c[i, j]
                    r[f"spread{i}"] = np.sqrt(np.mean(pool[:, 0].var(0)))
                    r[f"sequence{i}"] = np.sqrt(np.mean(pool.var(0)))
                    r[f"best{i}"] = costs[i, j].min()
                    r[f"median{i}"] = np.median(costs[i, j])
                    r[f"unique{i}"] = len(np.unique(pool[:, 0], axis=0))
            rows.append(r)
        if a != "zero" and t:
            prev = obs
with open("boundaries.csv", "w") as f:
    w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
    w.writeheader()
    w.writerows(rows)
fig, axes = plt.subplots(2, 2, figsize=(11, 6), layout="constrained")
for j, (ax, e) in enumerate(zip(axes.flat, ids)):
    for a, col in zip(arms, colors):
        ax.plot(series[a]["mm"][:, j], color=col, label=a, lw=2)
    ax.axhline(7.9916, ls="--", color="black", lw=1)
    ax.axvspan(28, 30, color="grey", alpha=0.14)
    ax.set(
        title=f"Start {e}",
        xlabel="Command boundary",
        ylabel="Mean keypoint gap (mm)",
        ylim=(0, max(12, max(series[a]["mm"][:, j].max() for a in arms) * 1.1)),
    )
    ax.legend(ncol=3, fontsize=8)
fig.suptitle("Insertion proxy   /   dashed threshold, shaded acceptance window")
fig.savefig("trajectories.png", dpi=150)
