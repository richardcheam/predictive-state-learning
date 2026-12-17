"""Private Q1 evidence join after full recovery. No inputs to the selectors."""

import json
from pathlib import Path
import numpy as np
from q1 import PASSES, IDS, digest, load, pose


def join(root):
    result = json.loads((root / "result.json").read_text())
    bank = load(root / "bank.npz")
    info = json.loads((root / "bank.json").read_text())
    assert json.loads((root / "final/status.json").read_text()) == dict.fromkeys(
        PASSES, "completed"
    )
    evidence = []
    for arm in PASSES:
        path = root / arm
        suffix = [load(path / f"pose{i:02}.npz") for i in range(24, 31)]
        tactile = [
            load(path / f"sensors{i:02}.npz")["tactile_force_field_right"]
            for i in range(24, 31)
        ]
        commands = np.stack(
            [np.load(path / f"command{t}.npy") for t in range(24, 30)], 1
        )
        sensors = load(path / "sensors30.npz")
        end = load(path / "endpoint.npz")
        slot = None if arm == "guard" else "abcd".index(arm[0])
        if slot is not None:
            assert digest(commands) == digest(bank["menu"][:, slot])
        motion, relative = [], []
        for x in suffix:
            h, r = pose(x, "ee")
            p, _ = pose(x, "plug")
            relative.append(r.inv().apply(p - h))
            motion.append((h, r))
        drift = np.linalg.norm(np.array(relative) - relative[0], axis=-1) * 1000
        actual = np.stack(
            [
                np.c_[b - a, (s * r.inv()).as_rotvec()]
                for (a, r), (b, s) in zip(motion, motion[1:])
            ],
            1,
        )
        for j, start in enumerate(IDS):
            key = info["records"][j]
            assert key["episode"] == start
            evidence.append(
                dict(
                    start=start,
                    arm=arm,
                    row=None if slot is None else key["rows"][slot],
                    action_sha=digest(commands[j]),
                    goal_sha=digest(bank["goal"][j]),
                    sensor_sha={k: digest(x[j]) for k, x in sensors.items()},
                    embedding_sha=digest(end["embedding"][j]),
                    O=float(end["observed"][j]),
                    P=None if slot is None else key["scores"]["P"][slot],
                    D=result["traces"][arm][-1]["D"][j],
                    gap_mm=[float(x["keypoints"][j].mean() * 1000) for x in suffix],
                    tactile_norm=[float(np.linalg.norm(x[j])) for x in tactile],
                    max_relative_origin_drift_mm=float(drift[:, j].max()),
                    tracking_dot=[
                        (commands[j, :, s] * actual[j, :, s]).sum(1).tolist()
                        for s in (slice(3), slice(3, 6))
                    ],
                )
            )
    diagnostics = []
    for group in result["pairs"]:
        pairs = [p["correct"] for p in group if p["eligible"]]
        counts = dict(corrected=0, reversed=0, ties=0, both_wrong=0, both_right=0)
        agreement = []
        for pair in pairs:
            a, b = pair["P"], pair["O"]
            agreement.append(1 if a == b else 0.5 if 0.5 in (a, b) else 0)
            k = (
                "ties"
                if 0.5 in (a, b)
                else "corrected"
                if a < b
                else "reversed"
                if a > b
                else "both_right"
                if a
                else "both_wrong"
            )
            counts[k] += 1
        diagnostics.append(
            dict(
                **counts,
                eligible=len(pairs),
                PO=float(np.mean(agreement)) if pairs else None,
            )
        )
    (root / "evidence.json").write_text(
        json.dumps(
            dict(records=evidence, diagnostics=diagnostics), indent=2, allow_nan=False
        )
    )


if __name__ == "__main__":
    join(Path.cwd())
