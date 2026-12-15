"""Frozen Q1 selectors and archive checks. No simulator dependency."""

from pathlib import Path
import hashlib, json
import numpy as np
from scipy.spatial.transform import Rotation as R
from scipy.spatial.distance import cdist

IDS = [68, 118, 137, 7]
PASSES = ["a", "aa", "b", "bb", "c", "d", "guard"]
EPS = 1e-6


def digest(x):
    a = np.asarray(x)
    assert a.dtype.kind in "buif" and np.isfinite(a).all()
    return hashlib.sha256(
        (a.dtype.str + str(a.shape)).encode() + a.tobytes()
    ).hexdigest()


def pose(x, key):
    return x[key + "_pos"].astype(float), R.from_quat(x[key + "_quat"])


def cost(x, g):
    vals = []
    for k in ("plug", "ee"):
        p, r = pose(x, k)
        q, t = pose(g, "goal_" + k)
        vals.extend(
            [
                np.linalg.norm(q - p, axis=-1) / 0.01,
                (t * r.inv()).magnitude() / np.deg2rad(15),
            ]
        )
    return np.maximum.reduce(vals)


def feedback(x, g):
    p, r = pose(x, "plug")
    goal, t = pose(g, "goal_plug")
    hand, _ = pose(x, "ee")
    rot = t * r.inv()

    def limit(v):
        return v / np.maximum(1, np.linalg.norm(v, axis=-1, keepdims=True)) * 0.5

    return np.concatenate(
        [
            limit((goal + rot.apply(hand - p) - hand) / 0.01),
            limit(rot.as_rotvec() / 0.05),
        ],
        1,
    ).astype("f")


def medoids(c):
    x = c.astype(float).reshape(100, 36)
    _, ix = np.unique(x, axis=0, return_index=True)
    ix.sort()
    assert len(ix) >= 4
    dist = cdist(x, x)
    chosen = []
    for _ in range(4):
        options = [int(i) for i in ix if i not in chosen]
        chosen.append(min(options, key=lambda i: dist[:, chosen + [i]].min(1).sum()))
        chosen.sort()
    assign = dist[:, chosen].argmin(1)
    result = []
    for k in range(4):
        rows = np.flatnonzero(assign == k)
        result.append(int(rows[dist[rows][:, rows].sum(0).argmin()]))
    return sorted(result)


def icp(x, y):
    x, y = x[:, :3].astype(float), y[:, :3].astype(float)
    start = x.mean(0)
    rot = R.identity()
    logs = []
    for _ in range(10):
        dist = cdist(x, y)
        idx = dist.argmin(1)
        res = dist.min(1)
        use = res.argsort(kind="stable")[: int(0.8 * len(x))]
        a, b = x[use], y[idx[use]]
        m, n = a.mean(0), b.mean(0)
        u, s, v = np.linalg.svd((a - m).T @ (b - n))
        r = R.from_matrix(v.T @ np.diag([1, 1, np.linalg.det(v.T @ u.T)]) @ u.T)
        logs.append([s.tolist(), float(res[use].mean()), int(len(np.unique(idx[use])))])
        rot = r * rot
        x = r.apply(x - m) + n
    return x.mean(0) - start, rot, logs


def ranks(v):
    x = np.asarray(v)
    diff = x[:, None] - x[None, :]
    return 0.5 + (diff > EPS).sum(1) + 0.5 * (abs(diff) <= EPS).sum(1)


def motions(c):
    t = c[..., :3].astype(float) * 0.01
    w = c[..., 3:].astype(float) * 0.05
    w[np.linalg.norm(w, axis=-1) <= 1e-6] = 0
    return t, w


def integrate(c, gains):
    t, w = motions(c)
    rot = R.identity()
    for r in R.from_rotvec(w * gains[1]):
        rot = r * rot
    return t.sum(0) * gains[0], rot


def gain(cmd, actual):
    return (
        float(np.clip((cmd * actual).sum() / (cmd**2).sum(), 0, 1))
        if (cmd**2).sum() >= 1e-12
        else 1.0
    )


def load(path):
    with np.load(path, allow_pickle=False) as z:
        return dict(z)


def make(ff, rows, out):
    goal = load(rows)
    assert goal["selection"][:, 0].tolist() == IDS
    prefix = {}
    for arm in ("ff", "pc", "zero"):
        for t in range(31):
            x = load(ff.parent / arm / f"pose{t:02}.npz")
            np.testing.assert_array_equal(cost(x, goal) < 1, x["success"])
            if arm == "ff" and t <= 24:
                sensors = load(ff / f"sensors{t:02}.npz")
                prefix[str(t)] = {k: digest(v) for k, v in {**x, **sensors}.items()}
    z = load(ff / "plan24.npz")
    cube = z["candidates"]
    assert cube.shape == (4, 4, 100, 6, 6) and np.max(abs(cube)) <= 1
    np.testing.assert_allclose(
        z["terminal"] + z["smooth"] + z["magnitude"], z["costs"], atol=1e-6, rtol=1e-5
    )
    best = z["elite"][-1, :, 0]
    np.testing.assert_array_equal(
        cube[-1, np.arange(4), best, 0], np.load(ff / "command24.npy")
    )
    np.testing.assert_array_equal(
        z["costs"][-1, np.arange(4), best], z["costs"][-1].min(1)
    )
    np.testing.assert_allclose(
        ((z["forecast"][:, -1] - z["goal"]) ** 2).sum(1),
        z["terminal"][-1, np.arange(4), best],
        rtol=1e-5,
    )
    hist = [load(ff / f"pose{t:02}.npz") for t in range(18, 25)]
    cmds = np.stack([np.load(ff / f"command{t:02}.npy") for t in range(24)])
    obs = load(ff / "sensors24.npz")
    menu = []
    records = []
    for j in range(4):
        idx = medoids(cube[0, j])
        c = cube[0, j, idx]
        menu.append(c)
        local = {k: v[j] for k, v in hist[-1].items()}
        target = {k: v[j] for k, v in goal.items() if k.startswith("goal_")}
        p, r = pose(local, "plug")
        hand, hr = pose(local, "ee")
        h = R.from_quat(np.stack([v["ee_quat"][j] for v in hist]))
        t, w = motions(cmds[-6:, j])
        gains = [
            gain(t, np.diff([v["ee_pos"][j] for v in hist], axis=0)),
            gain(w, (h[1:] * h[:-1].inv()).as_rotvec()),
        ]
        trans, rot, log = icp(obs["pointcloud"][j], target["goal_pointcloud"])
        scores = dict(
            P=z["terminal"][0, j, idx],
            stock=z["costs"][0, j, idx],
            energy=(c**2).mean((1, 2)),
            persistence=np.zeros(4),
        )
        for key, gs in [("nominal", [1, 1]), ("recent", gains), ("icp", [1, 1])]:
            vals = []
            for seq in c:
                dp, dr = integrate(seq, gs)
                if key == "icp":
                    vals.append(
                        max(
                            np.linalg.norm(dp - trans) / 0.01,
                            (dr * rot.inv()).magnitude() / np.deg2rad(15),
                        )
                    )
                else:
                    vals.append(
                        cost(
                            dict(
                                plug_pos=hand + dp + dr.apply(p - hand),
                                plug_quat=(dr * r).as_quat(),
                                ee_pos=hand + dp,
                                ee_quat=(dr * hr).as_quat(),
                            ),
                            target,
                        )
                    )
            scores[key] = np.asarray(vals)
        scores["hybrid"] = (ranks(scores["P"]) + ranks(scores["recent"])) / 2
        records.append(
            dict(
                episode=IDS[j],
                rows=idx,
                gains=gains,
                icp=log,
                scores={k: v.tolist() for k, v in scores.items()},
                choices={
                    k: np.flatnonzero(v - v.min() <= EPS).tolist()
                    for k, v in scores.items()
                },
                spread=[float(c[:, 0].std(0).mean()), float(c.std(0).mean())],
            )
        )
    packed = dict(
        menu=np.stack(menu),
        commands=cmds,
        goal=z["goal"],
        depth=np.load(ff / "depth.npy"),
    )
    np.savez(out / "bank.npz", **packed)
    info = dict(
        records=records,
        prefix=prefix,
        hashes={k: digest(v) for k, v in packed.items()},
        passes=PASSES,
        tie=EPS,
        protocol="99f7811912e956fb9acd33ef7055ccbedcb834d8",
    )
    (out / "bank.json").write_text(json.dumps(info, allow_nan=False, sort_keys=True))
    for rec in records:
        print(rec["episode"], rec["rows"], rec["choices"], rec["gains"])


if __name__ == "__main__":
    import sys

    make(Path(sys.argv[1]), Path(sys.argv[2]), Path.cwd())
