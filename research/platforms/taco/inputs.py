"""Generate a private minimal byte and hash manifest from pinned upstream metadata."""

import hashlib
import json
from pathlib import Path
import sys

MODEL = "pi05_lora_tacfield_pick_and_place_sim_replay_4x4"
STEP = f"checkpoints/{MODEL}/{MODEL}/29999/"
NORM = "assets/xiangxin0923/taco_pick_and_place_sim_replay_4x4/norm_stats.json"
REV = "ff5a976fcbfa3777b33509bb35b4e2f12b6919ca"


def select(base):
    def read(name):
        return json.loads((base / name).read_text())

    model = read("model.json")
    lock = read("lock.json")
    assets = read("assets.json")
    if (
        model["sha"] != REV
        or lock["revision"] != "b08187c759cb095bd05bbcb74070e7f75877a20d"
    ):
        raise ValueError("revision")
    if (
        assets["source_git_commit"] != lock["source_git"]["commit"]
        or sum(f["size"] for f in assets["files"]) != lock["total_size_bytes"]
    ):
        raise ValueError("manifest")
    result = {}
    for f in model["siblings"]:
        key = f["rfilename"]
        if key.startswith(STEP + "params/") or key in (
            STEP + NORM,
            STEP + "_CHECKPOINT_METADATA",
        ):
            result["model/" + key] = [f["size"], f["lfs"]["sha256"]]
    if len(result) != 24 or sum(a[0] for a in result.values()) != 6605980836:
        raise ValueError("model set")
    for f in assets["files"]:
        path = Path(f["path"])
        if any(path.is_relative_to(x) for x in lock["excluded_paths"]):
            continue
        result["assets/" + str(path)] = [f["size"], f["sha256"]]
    if len(result) != 542 or sum(a[0] for a in result.values()) != 12754889777:
        raise ValueError("asset set")
    for key, (_, sha) in result.items():
        if ".." in Path(key).parts or len(bytes.fromhex(sha)) != 32:
            raise ValueError(key)
    return result


def verify(root, entries):
    for key, (n, digest) in entries.items():
        path = (root / key).resolve(strict=True)
        if not path.is_relative_to(root.resolve()) or path.stat().st_size != n:
            raise ValueError(key)
        with path.open("rb") as f:
            h = hashlib.sha256()
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
            if h.hexdigest() != digest:
                raise ValueError(key)


if __name__ == "__main__":
    entries = select(Path(sys.argv[1]))
    if len(sys.argv) > 2:
        verify(Path(sys.argv[2]), entries)
    print(json.dumps(entries, sort_keys=True))
