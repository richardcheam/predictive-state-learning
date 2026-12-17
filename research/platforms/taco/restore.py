"""Independent operator recovery into an empty scratch directory."""

from pathlib import Path
import os
import hashlib, json, subprocess, re, tarfile, shutil, sys, time
from audit import audit
from taco_preflight import validate

RUN = os.environ.get("TACO_RUN", "psl-taco-vitasoy-01")
if not re.fullmatch(r"psl-taco-vitasoy-[0-9]{2}", RUN):
    raise ValueError("Invalid Taco attempt ID")
BASE = "gs://predictive-state-learning-p1-artifacts"


def restore(root, name):
    if not re.fullmatch(
        r"(planned|preflight|firm|gentle|final|part-(preflight|firm|gentle)-[0-9]+)",
        name,
    ):
        raise ValueError(name)
    prefix = f"{BASE}/runs/{RUN}/{name}"
    raw = subprocess.check_output(
        ["gcloud", "storage", "cat", prefix + ".receipt.json"], timeout=45
    )
    rec = json.loads(raw)
    if not (
        rec["artifact"] == prefix + ".tar.gz"
        and str(rec["generation"]).isdecimal()
        and 0 < rec["bytes"] <= 2**31
    ):
        raise ValueError("receipt")
    archive = root / (name + ".tar.gz")
    if not archive.exists():
        subprocess.run(
            [
                "gcloud",
                "storage",
                "cp",
                prefix + ".tar.gz#" + str(rec["generation"]),
                str(archive),
            ],
            check=True,
            timeout=240,
        )
    h = hashlib.sha256()
    with archive.open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    if archive.stat().st_size != rec["bytes"] or h.hexdigest() != rec["sha256"]:
        raise ValueError("hash")
    (root / (name + ".receipt.json")).write_bytes(raw)
    dest = root / name
    dest.mkdir()
    with tarfile.open(archive, "r:gz") as tar:
        budget = 4 << 30
        for member in tar:
            key = Path(member.name)
            if key.is_absolute() or ".." in key.parts:
                raise ValueError(key)
            if member.isdir():
                continue
            budget -= member.size
            if not member.isfile() or budget < 0:
                raise ValueError(key)
            path = dest / key
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as f:
                shutil.copyfileobj(tar.extractfile(member), f)
    return rec


def release(root, name, rec, goals):
    if name == "preflight":
        validate(root / name)
        if (
            "RTX PRO 6000" not in (root / name / "device.csv").read_text()
            or "VK_KHR_ray_tracing_pipeline"
            not in (root / name / "vulkan.txt").read_text()
        ):
            raise ValueError("GPU")
    elif name == "firm":
        if not audit(root / name / "events", goals, 0):
            raise ValueError("events")
    else:
        raise ValueError(name)
    record = json.loads((root / name / "challenge.json").read_text())
    if (
        record["run_id"] != RUN + "-" + name
        or record["expires"] <= time.time() + 15
        or not re.fullmatch("[a-f0-9]{32}", record["nonce"])
    ):
        raise ValueError("challenge")
    record.update(
        preflight_generation=rec["generation"], preflight_sha256=rec["sha256"]
    )
    path = root / (name + ".release.json")
    path.write_text(json.dumps(record))
    subprocess.run(
        [
            "gcloud",
            "storage",
            "cp",
            "--if-generation-match=0",
            str(path),
            f"{BASE}/inputs/gates/{RUN}-{name}.json",
        ],
        check=True,
        timeout=30,
    )


if __name__ == "__main__":
    root = Path(sys.argv[1])
    name = sys.argv[2]
    rec = restore(root, name)
    if len(sys.argv) == 5 and sys.argv[3] == "--release":
        release(root, name, rec, sys.argv[4])
