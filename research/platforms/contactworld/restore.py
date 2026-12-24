"""Private operator recovery. Never load pickled arrays or execute worker output."""

import argparse
import hashlib
import json
import re
import subprocess
import tarfile
import time
from pathlib import Path

import numpy as np


def restore(root, run, name):
    if not re.fullmatch("psl-cw-peg-[a-z0-9-]+", run) or name not in (
        "a",
        "aa",
        "b",
        "bb",
        "c",
        "d",
        "guard",
        "planned",
        "preflight",
        "ff",
        "pc",
        "zero",
        "final",
    ):
        raise ValueError("bad run or arm")
    prefix = f"gs://predictive-state-learning-p1-artifacts/runs/{run}/{name}"
    raw = subprocess.check_output(
        ["gcloud", "storage", "cat", prefix + ".receipt.json"], timeout=60
    )
    rec = json.loads(raw)
    if not (
        rec["artifact"] == prefix + ".tar.gz"
        and str(rec["generation"]).isdecimal()
        and 0 < rec["bytes"] <= 1024**3
    ):
        raise ValueError("receipt mismatch")
    archive = root / (name + ".tar.gz")
    if not archive.exists():
        subprocess.run(
            [
                "gcloud",
                "storage",
                "cp",
                rec["artifact"] + "#" + str(rec["generation"]),
                str(archive),
            ],
            timeout=240,
            check=True,
        )
    with archive.open("rb") as f:
        digest = hashlib.sha256()
        for chunk in iter(lambda: f.read(1048576), b""):
            digest.update(chunk)
        if (
            archive.stat().st_size != rec["bytes"]
            or digest.hexdigest() != rec["sha256"]
        ):
            raise ValueError("generation readback failed")
    (root / (name + ".receipt.json")).write_bytes(raw)
    folder = root / name
    folder.mkdir(exist_ok=True)
    total = 0
    with tarfile.open(archive) as t:
        for m in t:
            if m.isdir() and m.name in (".", "./"):
                continue
            total += m.size
            if (
                not m.isfile()
                or not re.fullmatch(r"(?:\./)?[a-zA-Z0-9][a-zA-Z0-9_.-]*", m.name)
                or total > 2**30
            ):
                raise ValueError("bad archive member")
            dest = folder / Path(m.name).name
            source = t.extractfile(m).read()
            if dest.exists() and dest.read_bytes() != source:
                raise ValueError("conflicting evidence")
            dest.write_bytes(source)
    return rec


def check(folder, arm):
    import cv2

    steps = 1 if arm == "preflight" else 30
    for i in range(4):
        reader = cv2.VideoCapture(str(folder / f"lane{i}.mp4"))
        try:
            for _ in range(steps + 1):
                ok, frame = reader.read()
                if not ok or not np.ptp(frame):
                    raise ValueError("video verification failed")
            if reader.read()[0]:
                raise ValueError("unexpected extra frame")
        finally:
            reader.release()
    for i in range(steps + 1):
        for kind in ["pose", "sensors"]:
            with np.load(folder / f"{kind}{i:02}.npz", allow_pickle=False) as z:
                assert all(np.isfinite(z[k]).all() for k in z)
        if i == steps:
            break
        cmd = np.load(folder / f"command{i:02}.npy", allow_pickle=False)
        if arm in ("a", "aa", "b", "bb", "c", "d", "guard") and i >= 24:
            continue
        if arm == "zero" or (arm == "preflight" and i):
            assert not cmd.any()
            continue
        with np.load(folder / f"plan{i:02}.npz", allow_pickle=False) as z:
            assert all(np.isfinite(z[k]).all() for k in z)
            np.testing.assert_allclose(
                z["terminal"] + z["smooth"] + z["magnitude"],
                z["costs"],
                rtol=1e-5,
                atol=1e-6,
            )
            best = z["elite"][-1, :, 0]
            idx = np.arange(4)
            np.testing.assert_array_equal(z["candidates"][-1, idx, best, 0], cmd)
            np.testing.assert_array_equal(
                z["costs"][-1, idx, best], z["costs"][-1].min(1)
            )
            assert z["observed_next"].shape == z["forecast"][:, 0].shape
    print("Independent readback passed", arm)


def release(folder, rec, run):
    record = json.loads((folder / "challenge.json").read_text())
    if (
        record["run_id"] != run
        or not record["nonce"]
        or not time.time() + 15 < record["expires"] <= time.time() + 1800
    ):
        raise ValueError("invalid release")
    record.update(
        preflight_generation=rec["generation"], preflight_sha256=rec["sha256"]
    )
    path = folder.parent / "release.json"
    with path.open("x") as out:
        json.dump(record, out)
    subprocess.run(
        [
            "gcloud",
            "storage",
            "cp",
            "--if-generation-match=0",
            str(path),
            f"gs://predictive-state-learning-p1-artifacts/inputs/gates/{run}.json",
        ],
        check=True,
        timeout=45,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run")
    parser.add_argument("arm")
    parser.add_argument("--verified-vm-deadline-and-logging", action="store_true")
    args = parser.parse_args()
    root = Path.cwd()
    receipt = restore(root, args.run, args.arm)
    if args.arm not in ("planned", "final"):
        check(root / args.arm, args.arm)
    if args.arm == "preflight" and args.verified_vm_deadline_and_logging:
        release(root / args.arm, receipt, args.run)
