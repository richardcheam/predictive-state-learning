"""Private S2 summaries. Run after s2.py from the same directory."""

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

matplotlib.use("Agg")
import matplotlib.pyplot as plt

x = pd.read_csv("boundaries.csv")
ids = [68, 118, 137, 7]
arms = ["ff", "pc", "zero"]


def axis(q):
    return Rotation.from_quat(q).as_matrix()[:, :, 2]


residuals = []
for a in arms:
    folder = Path("../evidence-capture") / a
    ratios = []
    prev = None
    for t in range(31):
        with np.load(folder / f"pose{t:02}.npz") as p:
            u, v = axis(p["plug_quat"]), axis(p["socket_quat"])
            base = p["plug_pos"] - p["socket_pos_gt"]
            gaps = np.linalg.norm(
                base[:, None]
                + (u - v)[:, None] * np.linspace(-0.25, 0.25, 4)[None, :, None],
                axis=-1,
            )
            residuals.append(abs(gaps - p["keypoints"]).max())
            x.loc[(x.arm == a) & (x.boundary == t), "tilt"] = np.degrees(
                np.arccos(np.clip((u * v).sum(1), -1, 1))
            )
        if t and a == "ff":
            with np.load(folder / f"plan{t - 1:02}.npz") as z:
                obs = z["observed_next"]
                if prev is not None:
                    ratios.append([obs - z["forecast"][:, 0], obs - prev])
                prev = obs
    if ratios:
        for block in (slice(None, 512), slice(512, None)):
            energy = (np.array(ratios, dtype=float)[..., block] ** 2).sum((0, 3))
            print(
                block,
                "relative errors",
                np.sqrt(energy[0] / energy[1]),
                np.sqrt(energy[0].sum() / energy[1].sum()),
            )
assert max(residuals) < 1e-7
print("Maximum absolute geometry residual m", max(residuals))
x.to_csv("diagnostics.csv", index=False)
fig, axes = plt.subplots(2, 3, figsize=(13, 7), layout="constrained")
for i, a in enumerate(arms[:2]):
    v = x[(x.arm == a) & (x.boundary > 0)].copy()
    v["gain"] = v.best0 - v.best3
    assert len(v) == 120
    print(
        a,
        v[
            [
                "spread0",
                "spread1",
                "spread2",
                "spread3",
                "sequence0",
                "sequence3",
                "best0",
                "best1",
                "best2",
                "best3",
                "smooth",
                "magnitude",
                "terminal",
            ]
        ].median(),
    )
    print(
        "min unique, argmin changes, cost gains, gap reductions",
        v.unique3.min(),
        v.rank_flip.sum(),
        (v.gain > 0).sum(),
        (v.progress > 0).sum(),
    )
    q = v[v.boundary > 1]
    print(
        "pooled relative",
        np.linalg.norm(q.error) / np.linalg.norm(q.persistence),
        "wins",
        (q.error < q.persistence).sum(),
    )
    for k in ["costs", "gain", "spread3", "error", "smooth", "magnitude"]:
        print(k, "Spearman vs progress", v[k].corr(v.progress, "spearman"))
    for j, e in enumerate(ids):
        r = v[v.episode == e]
        q = r.iloc[1:]
        val = np.linalg.norm(q.error) / np.linalg.norm(q.persistence)
        print(
            e, val, (q.error < q.persistence).sum(), r.gain.corr(r.progress, "spearman")
        )
        color = ["#006d77", "#c05228", "#555983", "#927127"][j]
        axes[i, 0].bar(str(e), val, color=color)
        axes[i, 1].plot(
            range(1, 5),
            [r[f"best{k}"].median() for k in range(4)],
            "o-",
            color=color,
            label=str(e),
        )
        axes[i, 2].scatter(r.gain, r.progress, s=13, alpha=0.72, color=color)
    axes[i, 0].axhline(1, ls="--", color="black")
    axes[i, 0].set(
        ylim=(0.90, 1.16),
        ylabel=a.upper() + " · ratio",
        title="One-step RMSE / persistence",
        xlabel="Start · lower is better",
    )
    axes[i, 1].set(title="Median best cost", xlabel="CEM iteration", xticks=range(1, 5))
    axes[i, 1].legend(ncol=2, fontsize=8)
    axes[i, 2].axhline(0, color="#444444", lw=0.8)
    axes[i, 2].set(
        title="Selected action only",
        xlabel="Best cost reduction from round 1 to 4",
        ylabel="Gap reduction (mm)",
    )
fig.savefig("prediction-search.png", dpi=150)
