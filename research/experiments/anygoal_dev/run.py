"""One exclusive ledger. No resume, replacements or post-hit continuation."""

import json, time, hashlib
from concurrent.futures import ProcessPoolExecutor
from physics import D, World, np
from planner import plan, update


def encode(o):
    return json.dumps(o, default=lambda v: v.tolist(), allow_nan=False)


def job(w, x, g, name, odds, path):
    start = time.perf_counter()
    warm = np.zeros((10, 2))
    seen = False
    with path.open("x") as out:
        print(encode(dict(x=x, g=g, arm=name, initial=odds)), file=out)
        for k in range(50):
            p = float(odds) if name == "known" else np.exp(-np.logaddexp(0, -odds))
            t = time.perf_counter()
            a, warm, f, n = plan(x.copy(), g.copy(), p, name == "robust", warm, k)
            latency = time.perf_counter() - t
            assert n <= 2560 and (abs(a) <= 1).all()
            w.contacts = 0
            obs, _, hit, _, _ = w.step(a)
            y = obs["state"].round(9)
            tt = time.perf_counter()
            post, e = update(odds, y, f)
            if name in ("A", "fresh", "retained"):
                odds = post
            filtering = time.perf_counter() - tt
            seen = seen or w.contacts > 0
            print(
                encode(
                    dict(
                        step=k + 1,
                        p=p,
                        a=a,
                        y=y,
                        f=f,
                        residual=e,
                        odds=odds,
                        contacts=w.contacts,
                        hit=hit,
                        placement=w.block_goal_reached(g, y),
                        search=n,
                        planning=latency,
                        filtering=filtering,
                        elapsed=time.perf_counter() - start,
                    )
                ),
                file=out,
                flush=True,
            )
            if not seen:
                assert np.allclose(y[2:5], x[2:5], rtol=0, atol=1e-9) and np.allclose(
                    f[0], f[1], rtol=0, atol=1e-9
                )
            x = y
            if hit:
                break
    return odds


def pair(i):
    data = json.loads((D / "dev.json").read_bytes())
    names = ["stackt", "pusht_antigoal"][:: 1 - 2 * (i % 2)]
    carry = {}
    for role, family in enumerate(names):
        s, g = np.array(data[family]["rows"][i]["states"])
        expected = s.copy()
        expected[:2] += 0.01 * s[5:]
        pending = []
        for sign in (-1, 1):
            for name in (["known", "fresh", "retained", "robust"] if role else ["A"]):
                w = World(s, g, sign)
                x = w._get_obs()
                assert (
                    w.impulse == 0
                    and w.contacts == 0
                    and np.allclose(x, expected, rtol=0, atol=1e-10)
                )
                # Canonicalize sub-ulp origin arithmetic, including at later decisions.
                assert np.array_equal(x.round(9), expected.round(9))
                pending.append((sign, name, w, x.round(9)))
        for sign, name, w, x in pending:
            odds = {"known": int(sign == 1), "retained": carry.get(sign, 0)}.get(
                name, 0.0
            )
            result = job(w, x, g, name, odds, D / "run" / f"{i}_{sign}_{name}.jsonl")
            if not role:
                carry[sign] = result
            print(i, sign, name, flush=True)


if __name__ == "__main__":
    assert __debug__
    for line in open("freeze.sha256"):
        sha, path = line.split()
        assert hashlib.sha256(open(path, "rb").read()).hexdigest() == sha
    (D / "run").mkdir()
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(pair, range(6)))
