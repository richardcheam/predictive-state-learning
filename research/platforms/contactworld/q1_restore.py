"""Independent readback before operator release. Run from a fresh private output directory."""

import sys, json
from pathlib import Path
import numpy as np
from restore import restore, check, release
from q1 import PASSES, digest, load


def verify(root, name, bank, config):
    path = root / name
    check(path, name)
    ref = root / ("b" if name == "bb" else "a")
    for t in range(31):
        keys = {}
        for prefix in ("pose", "sensors", "audit"):
            keys.update(
                {k: digest(x) for k, x in load(path / f"{prefix}{t:02}.npz").items()}
            )
        if t == 0:
            keys["depth"] = digest(np.load(path / "depth.npy"))
            assert keys["depth"] == config["hashes"]["depth"]
        file = f"hash{t:02}.json"
        assert keys == json.loads((path / file).read_text())
        if t <= 24:
            assert all(keys[k] == h for k, h in config["prefix"][str(t)].items())
        if name != "a" and (t <= 24 or name in ("aa", "bb")):
            assert keys == json.loads((ref / file).read_text())
        if t < 30:
            cmd = np.load(path / f"command{t:02}.npy")
            assert np.isfinite(cmd).all() and abs(cmd).max() <= 1
            if t < 24:
                assert digest(cmd) == digest(bank["commands"][t])
                assert (
                    digest(load(path / f"plan{t:02}.npz")["goal"])
                    == config["hashes"]["goal"]
                )
            elif name != "guard":
                assert digest(cmd) == digest(
                    bank["menu"][:, "abcd".index(name[0]), t - 24]
                )
    end = load(path / "endpoint.npz")
    np.testing.assert_allclose(
        ((end["embedding"] - bank["goal"]) ** 2).sum(1), end["observed"], rtol=1e-5
    )
    if name in ("aa", "bb"):
        repeat = load(ref / "endpoint.npz")
        assert all(digest(end[k]) == digest(repeat[k]) for k in end)
    print("Q1 verified", name)


if __name__ == "__main__":
    root = Path.cwd()
    run = sys.argv[1]
    bank = load(root / "bank.npz")
    config = json.loads((root / "bank.json").read_text())
    receipt = None
    for name in sys.argv[2:]:
        if name == "--release":
            assert sys.argv[2:] == ["a", "aa", "--release"]
            release(root / "aa", receipt, run)
            break
        receipt = restore(root, run, name)
        if name in PASSES:
            verify(root, name, bank, config)
        if name == "planned":
            assert (root / "planned/bank.json").read_bytes() == (
                root / "bank.json"
            ).read_bytes()
