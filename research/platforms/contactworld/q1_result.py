"""Offline utility, physical traces and matched ranking diagnostics."""

import json, itertools
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as R
from q1 import PASSES, cost, ranks, load, EPS, pose, feedback


def metrics(x, g):
    v = {"D": cost(x, g), "hit": x["success"], "insert": x["insertion"]}
    np.testing.assert_array_equal(v["D"] < 1, x["success"])
    d = x["plug_pos"] - x["socket_pos_gt"]
    u = R.from_quat(x["plug_quat"]).as_matrix()[:, :, 2]
    n = R.from_quat(x["socket_quat"]).as_matrix()[:, :, 2]
    h = (d * n).sum(1)
    v.update(
        world_z=d[:, 2],
        axis=h,
        lateral=np.linalg.norm(d - n * h[:, None], axis=1),
        tilt=np.rad2deg(np.arccos(np.clip((u * n).sum(1), -1, 1))),
    )
    for k in ("plug", "ee"):
        p, r = pose(x, k)
        q, t = pose(g, "goal_" + k)
        v[k + "_mm"] = 1000 * np.linalg.norm(p - q, axis=1)
        v[k + "_deg"] = np.rad2deg((t * r.inv()).magnitude())
    return {k: x.tolist() for k, x in v.items()}


def compare(D, insert, scores, guard, guard_insert):
    choices = {}
    for key, v in scores.items():
        w = (v - v.min(1, keepdims=True) <= EPS).astype(float)
        w /= w.sum(1, keepdims=True)
        choices[key] = {
            "D": (D * w).sum(1),
            "hit": ((D < 1) * w).sum(1),
            "both": ((D < 1) * insert * w).sum(1),
            "ranks": np.stack([ranks(x) for x in v]),
            "first": np.argmax(w, 1),
        }
    comparisons = []
    ag = {k: [] for k in scores}
    for j, d in enumerate(D):
        pairs = []
        for a, b in itertools.combinations(range(4), 2):
            lo, hi = sorted([d[a], d[b]])
            eligible = hi - lo >= 0.20 or (lo <= 0.95 and hi >= 1.05)
            order = {}
            for k, v in scores.items():
                diff = v[j, a] - v[j, b]
                order[k] = 0.5 if abs(diff) <= EPS else float(diff * (d[a] - d[b]) > 0)
            pairs.append(dict(pair=[a, b], eligible=bool(eligible), correct=order))
        comparisons.append(pairs)
        eligible = [p["correct"] for p in pairs if p["eligible"]]
        if len(eligible) >= 2:
            for k in scores:
                ag[k].append(np.mean([p[k] for p in eligible]))
    for k, v in choices.items():
        v["regret"] = v["D"] - D.min(1)
        v["agreement"] = np.array(ag[k])
    rivals = ["nominal", "recent", "energy", "persistence", "icp"]
    model = choices["P"]
    minmean = min(choices[k]["D"].mean() for k in rivals)
    best = min(minmean, D.mean(0).min())
    top = [choices[k] for k in rivals if choices[k]["D"].mean() <= best + EPS]
    top.extend(
        dict(D=D[:, i], hit=(D[:, i] < 1).astype(float))
        for i in range(4)
        if D[:, i].mean() <= best + EPS
    )
    headroom = D.mean(0).min() - D.min(1).mean()
    gates = dict(
        headroom=len(ag["P"]) >= 3 and headroom >= 0.10,
        ranking=len(ag["P"]) >= 3
        and model["agreement"].mean() >= 0.70
        and all(
            model["agreement"].mean() - choices[k]["agreement"].mean() >= 0.10
            and (model["agreement"] > choices[k]["agreement"]).sum() >= 3
            for k in rivals
            if choices[k]["agreement"].mean()
            >= max(choices[r]["agreement"].mean() for r in rivals) - EPS
        ),
        utility=all(
            v["D"].mean() - model["D"].mean() >= 0.10
            and (model["D"] < v["D"]).sum() >= 3
            and (model["hit"] >= v["hit"]).all()
            and model["hit"].sum() - v["hit"].sum() >= 1
            for v in top
        ),
        hybrid=choices["recent"]["D"].mean() - choices["hybrid"]["D"].mean() >= 0.05,
        feedback=guard.mean() - model["D"].mean() >= 0.10
        and model["hit"].sum() >= (guard < 1).sum()
        and model["both"].sum() >= ((guard < 1) & guard_insert).sum(),
    )
    return dict(
        pairs=comparisons,
        choices=choices,
        headroom=headroom,
        gates=gates,
        D=D,
        physical_rank=np.stack([ranks(x) for x in D]),
        scores=scores,
    )


def main(root, goals):
    g = load(goals)
    bank = json.loads((root / "bank.json").read_text())
    traces = {}
    for a in PASSES:
        poses = [load(root / a / f"pose{i:02}.npz") for i in range(24, 31)]
        traces[a] = [metrics(x, g) for x in poses]
        if a == "guard":
            for t, x in enumerate(poses[:-1]):
                np.testing.assert_allclose(
                    feedback(x, g),
                    np.load(root / a / f"command{t + 24:02}.npy"),
                    atol=1e-6,
                )

    def end(k):
        return np.array([traces[a][-1][k] for a in "abcd"]).T

    scores = {
        k: np.array([r["scores"][k] for r in bank["records"]], float)
        for k in bank["records"][0]["scores"]
    }
    scores["O"] = np.stack(
        [load(root / a / "endpoint.npz")["observed"] for a in "abcd"], 1
    )
    guard = traces["guard"][-1]
    result = compare(
        end("D"), end("insert"), scores, np.array(guard["D"]), np.array(guard["insert"])
    )
    result["traces"] = traces
    (root / "result.json").write_text(
        json.dumps(result, default=lambda a: a.tolist(), allow_nan=False, indent=2)
    )


if __name__ == "__main__":
    import sys

    main(Path.cwd(), sys.argv[1])
