"""Private, self-contained gallery built from the 372 archived video frames and sidecars."""

import base64
import csv
import json
from pathlib import Path

import cv2
import numpy as np

source = Path("../evidence-capture")
with open("boundaries.csv") as f:
    rows = list(csv.DictReader(f))
cards = []
for j, e in enumerate([68, 118, 137, 7]):
    for arm, name in zip(
        ["ff", "pc", "zero"], ["Visual + tactile", "Point cloud", "Zero command"]
    ):
        d = source / arm
        v = cv2.VideoCapture(str(d / f"lane{j}.mp4"))
        frames = []
        for t in range(31):
            ok, frame = v.read()
            assert ok
            ok, b = cv2.imencode(".png", frame)
            assert ok
            (r,) = [
                r
                for r in rows
                if (r["episode"], r["arm"], r["boundary"]) == (str(e), arm, str(t))
            ]
            with np.load(d / f"sensors{t:02}.npz") as z:
                xyz = z["pointcloud"][j][:, [0, 2]]
                field = np.linalg.norm(z["tactile_force_field_right"][j], axis=0)
            cmd = (
                np.load(d / f"command{t - 1:02}.npy")[j].round(4).tolist() if t else []
            )
            frames.append(
                {
                    "img": base64.b64encode(b).decode(),
                    "mm": float(r["mm"]),
                    "joint": int(r["joint"]),
                    "cloud": xyz.astype(float).round(4).tolist(),
                    "cmd": cmd,
                    "field": field.astype(float).round(6).tolist(),
                }
            )
        assert not v.read()[0]
        v.release()
        cards.append({"name": name, "episode": e, "frames": frames})
html = Path(__file__).with_name("gallery.html").read_text()
Path("index.html").write_text(
    html.replace("/*ARCHIVE*/", json.dumps(cards, separators=(",", ":")))
)
