"""Offline audit. Does not import the runner or physics."""

import csv, json, sys
from pathlib import Path
import numpy as np
from itertools import combinations

arms = ["A", "known", "fresh", "retained", "robust"]


def wrap(t):
    return np.arctan2(np.sin(t), np.cos(t))


def first(mask):
    return int(np.argmax(mask) + 1) if np.any(mask) else 0


def read(root):
    data = json.loads((root / "dev.json").read_text())
    assert len(list((root / "run").glob("*.jsonl"))) == 60
    for i in range(6):
        for sign in (-1, 1):
            for j, arm in enumerate(arms):
                h, *r = map(
                    json.loads,
                    (root / "run" / f"{i}_{sign}_{arm}.jsonl").read_text().splitlines(),
                )
                s, g = np.array(
                    data[["stackt", "pusht_antigoal"][(i + int(j > 0)) % 2]]["rows"][i][
                        "states"
                    ]
                )
                s[:2] += 0.01 * s[5:]
                assert (
                    h["arm"] == arm
                    and np.array_equal(h["g"], g)
                    and np.array_equal(h["x"], s.round(9))
                )
                n = len(r)

                def col(k):
                    return np.array([a[k] for a in r])

                assert (
                    np.array_equal(col("step"), np.arange(1, n + 1))
                    and (abs(col("a")) <= 1).all()
                )
                y = np.vstack([h["x"], col("y")])
                err = y - g
                xy = np.linalg.norm(err[:, 2:4], axis=1)
                deg = abs(np.degrees(wrap(err[:, 4])))
                hit = (np.linalg.norm(err[:, :4], axis=1) < 20) & (deg < 20)
                block = (xy < 20) & (deg < 20)
                placement = (xy < 20) & (deg < 1)
                assert np.array_equal(hit[1:], col("hit")) and np.array_equal(
                    placement[1:], col("placement")
                )
                assert (n == 50 or hit[-1]) and n <= 50 and not hit[1:-1].any()
                c = first(col("contacts") > 0)
                if c:
                    assert np.max(abs(y[:c, 2:5] - y[0, 2:5])) < 1e-8
                prior = (
                    carry if arm == "retained" else int(arm == "known" and sign == 1)
                )
                assert h["initial"] == prior
                e = y[1:, None, 2:5] - col("f")
                e[:, :, 2] = wrap(e[:, :, 2])
                assert np.allclose(e, col("residual"))
                q = (e[:, :, :2] ** 2).sum(2) + np.degrees(e[:, :, 2]) ** 2
                z = (
                    prior + np.cumsum((q[:, 0] - q[:, 1]) / 2)
                    if arm in ("A", "retained", "fresh")
                    else np.full(n, prior)
                )
                assert np.allclose(z, col("odds"), atol=1e-8)
                if arm == "A":
                    carry = r[-1]["odds"]
                    ah = int(hit[-1])
                    an = n
                true = np.exp(-np.logaddexp(0, -sign * z))
                if arm == "known":
                    true[:] = 1
                assert np.allclose(
                    col("p"),
                    (
                        np.full(n, prior)
                        if arm == "known"
                        else np.exp(-np.logaddexp(0, -np.r_[prior, z[:-1]]))
                    ),
                )
                conf = first(np.minimum.accumulate(true[::-1])[::-1] >= 0.95)
                wrong = first(true <= 0.05)
                rapid = int(c > 0 and conf == c and not wrong)
                t = c or 1
                yield dict(
                    pair=i,
                    sign=sign,
                    arm=arm,
                    n=n,
                    score=n if hit[-1] else 51,
                    hit=int(hit[-1]),
                    joint=int(hit[-1]) * ah,
                    total=an + n if j else n,
                    zero=int(hit[0]),
                    block=first(block[1:]),
                    strict=first(placement[1:]),
                    xy=xy[-1],
                    deg=deg[-1],
                    contact=c,
                    contact_steps=sum(col("contacts") > 0),
                    dx=xy[t - 1] - xy[t] if c else None,
                    dyaw=deg[t - 1] - deg[t] if c else None,
                    move=np.linalg.norm(y[t, 2:4] - y[t - 1, 2:4]) if c else None,
                    rotation=np.degrees(wrap(y[t, 4] - y[t - 1, 4])) if c else None,
                    confidence=true[t - 1] if c else None,
                    last=true[-1],
                    wrong=wrong,
                    sustained=conf,
                    rapid=rapid,
                    planning=sum(col("planning")),
                    elapsed=r[-1]["elapsed"],
                    predictions=sum(col("search")),
                )


def report(rows):
    def v(a, k):
        return np.array([float(r[k]) for r in rows if r["arm"] == a])

    for a in arms:
        print(
            a,
            *[
                int(sum(v(a, k)))
                for k in [
                    "n",
                    "score",
                    "hit",
                    "joint",
                    "zero",
                    "total",
                    "contact_steps",
                    "rapid",
                    "predictions",
                ]
            ],
            *[
                sum(v(a, k) > 0).item()
                for k in ["block", "strict", "contact", "wrong", "sustained"]
            ],
            *[round(float(sum(v(a, k))), 3) for k in ["planning", "elapsed"]],
            *[round(float(np.mean(v(a, k))), 3) for k in ["xy", "deg"]],
        )
    rng = np.random.default_rng(42)
    idx = np.column_stack([rng.choice(np.arange(j, 6, 2), (10000, 3)) for j in (0, 1)])
    for a, b in combinations(arms[1:], 2):
        d = (v(b, "score") - v(a, "score")).reshape(6, 2).mean(1)
        print(
            a,
            b,
            d,
            d.mean(),
            d[::2].mean(),
            d[1::2].mean(),
            np.percentile(d[idx].mean(1), [2.5, 97.5]),
            "net",
            np.mean(0.1 * (v(b, "n") - v(a, "n")) + v(b, "elapsed") - v(a, "elapsed")),
        )


if __name__ == "__main__":
    if len(sys.argv) > 1:
        rows = list(read(Path(sys.argv[1])))
        with open("jobs.csv", "w") as f:
            w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    else:
        with open("jobs.csv") as f:
            rows = list(csv.DictReader(f))
    report(rows)
