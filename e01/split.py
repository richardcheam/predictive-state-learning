"""Unit-level development / held-out split and the sealed test manifest (M2 prerequisite P6).

Units are (layout, za, zb) over the four hidden layouts (64 units). The split uses the same seeded hash as
analysis.eval_diversity (SPLIT_SEED), so an evaluation unit has the same split in M1 reports and in M2 work. The held-out
(test) units are listed with a SHA-256 over the sorted unit ids; code that loads units refuses the test split unless the
caller passes allow_test=True, which no E0 or pilot code does.
"""
from __future__ import annotations

import hashlib
import json
import os

from . import world as W

SPLIT_SEED = "e01-m1-split-v1"


def all_units():
    return [(L.name, za, zb) for L in W.HIDDEN_LAYOUTS for za in W.KEY_COLOURS for zb in W.KEY_COLOURS]


def split_of(unit) -> str:
    h = int.from_bytes(hashlib.blake2b(f"{SPLIT_SEED}|{unit}".encode(), digest_size=4).digest(), "big") % 100
    return "train" if h < 60 else "val" if h < 80 else "test"


def manifest():
    sp = {"train": [], "val": [], "test": []}
    for u in all_units():
        sp[split_of(u)].append(list(u))
    digest = lambda xs: hashlib.sha256(json.dumps(sorted(xs)).encode()).hexdigest()
    return dict(split_seed=SPLIT_SEED, rule="blake2b(seed|unit) % 100 < 60 train, < 80 val, else test", n_units=len(all_units()),
                counts={k: len(v) for k, v in sp.items()}, units=sp, sha256_test_units=digest(sp["test"]),
                sha256_dev_units=digest(sp["train"] + sp["val"]))


def write_manifest(path):
    m = manifest()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(m, f, indent=1)
    return m


def load_units(split: str, allow_test: bool = False):
    if split == "test" and not allow_test:
        raise PermissionError("the held-out test split is sealed; development code must not load it")
    return [u for u in all_units() if split_of(u) == split]


def verify_manifest(path):
    """True iff the committed manifest still equals the one the rule produces (and so the test units never moved)."""
    return json.load(open(path)) == manifest()
