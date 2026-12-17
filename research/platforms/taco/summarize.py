"""Recompute native predicates and plot synchronized force and motion evidence."""

import argparse
import json
from pathlib import Path
import subprocess

from audit import audit


def summarize(root, goals):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 2, figsize=(12, 7), sharex="col", layout="constrained")
    outcomes = {}
    for task, name in enumerate(("firm", "gentle")):
        path = root / name
        if not (path / "result.json").is_file():
            for ax in axes[:, task]:
                ax.set_axis_off()
            axes[0, task].set_title(f"{name.capitalize()} · no completed evidence")
            continue
        rows = audit(path / "events", goals, task)
        videos = []
        for video in sorted((path / "debug").rglob("preview.mp4")):
            subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-xerror",
                    "-i",
                    str(video),
                    "-f",
                    "null",
                    "-",
                ],
                check=True,
                timeout=120,
            )
            videos.append(str(video.relative_to(root)))
        outcomes[name] = dict(
            steps=len(rows),
            final_streak=int(rows[-1]["streak"]),
            squeeze_peak_n=max(float(row["squeeze_N"]) for row in rows),
            applied_peak_n=max(float(row["applied_N"]) for row in rows),
            contact_boundaries=sum(int(row["pad_contact"]) for row in rows),
            videos=videos,
        )
        times = [row["time_s"] for row in rows]
        for ax, fields, label in zip(
            axes[:, task],
            (("squeeze_N", "applied_N"), ("height_m",), ("streak",)),
            ("Force (N)", "Object height (m)", "Placement streak"),
        ):
            for field in fields:
                ax.plot(times, [row[field] for row in rows], label=field)
            ax.set_ylabel(label)
            ax.grid(alpha=0.2)
            if len(fields) > 1:
                ax.legend()
        axes[0, task].set_title(name.capitalize())
        axes[-1, task].set_xlabel("Simulator time (s)")
    if outcomes:
        fig.savefig(root / "force-and-motion.png", dpi=180)
        (root / "outcomes.json").write_text(json.dumps(outcomes, indent=2))
    plt.close(fig)
    return outcomes


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("goals", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.root, args.goals), indent=2))
