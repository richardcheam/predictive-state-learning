"""Offline geometry from trace coordinates. One row per world."""

import json, sys
import numpy as np
from pathlib import Path

out = [
    '<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="2580" viewBox="0 0 1040 2580"><rect width="100%" height="100%" fill="#fafafa"/>'
]


def label(x, y, t):
    out.append(
        f'<text x="{x}" y="{y}" font-family="sans-serif" font-size="16">{t}</text>'
    )


def points(p):
    return " ".join(f"{x:.2f},{y:.2f}" for x, y in p)


def tee(s, color):
    a = s[4]
    c, t = np.cos(a), np.sin(a)
    p = (
        np.array(
            [
                [-60, 0],
                [60, 0],
                [60, 30],
                [15, 30],
                [15, 120],
                [-15, 120],
                [-15, 30],
                [-60, 30],
            ]
        )
        @ [[c, t], [-t, c]]
        + s[2:4]
    )
    out.append(
        f'<polygon points="{points(p)}" fill="{color}" fill-opacity=".12" stroke="{color}" stroke-width="4"/>'
    )


label(
    16,
    25,
    "Development pairs   /   grey start, green target, blue final T   /   amber pusher path, red first contact command endpoint",
)
for j, arm in enumerate(["A", "known", "fresh", "retained", "robust"]):
    label(75 + 194 * j, 58, ["Acquisition", "Known", "Fresh", "Retained", "Robust"][j])
    for k in range(12):
        i = k // 2
        s = 2 * (k % 2) - 1
        h, *r = map(
            json.loads,
            (Path(sys.argv[1]) / "run" / f"{i}_{s}_{arm}.jsonl")
            .read_text()
            .splitlines(),
        )
        x, y = 74 + 194 * j, 74 + k * 208
        if not j:
            label(10, y + 90, f"{i} / {s:+}")
        out.append(
            f'<g transform="translate({x} {y}) scale(.35)"><rect width="512" height="512" fill="white" stroke="#ddd"/>'
        )
        tee(h["x"], "#696969")
        tee(h["g"], "#008858")
        tee(r[-1]["y"], "#184795")
        p = np.array([h["x"]] + [a["y"] for a in r])
        for l, color in [(0, "#d78912"), (2, "#184795")]:
            out.append(
                f'<polyline points="{points(p[:,l:l+2])}" fill="none" stroke="{color}" stroke-width="4"/>'
            )
        for a in r:
            if a["contacts"]:
                u, v = a["y"][:2]
                out.append(f'<circle cx="{u}" cy="{v}" r="9" fill="#c33"/>')
                break
        out.append("</g>")
        label(
            x, y + 196, f"{len(r)} commands · " + ("hit" if r[-1]["hit"] else "limit")
        )
Path("gallery.svg").write_text("\n".join(out + ["</svg>"]))
