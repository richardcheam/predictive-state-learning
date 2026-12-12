"""Supervise the smoke cases and stage immutable artifact bundles."""

import argparse
from functools import partial
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import time
import uuid

from driver import write_json


CASES = (
    ("libero_spatial", 0), ("libero_spatial", 4), ("libero_spatial", 8),
    ("libero_object", 0), ("libero_object", 5), ("libero_object", 9),
    ("libero_goal", 3), ("libero_goal", 5), ("libero_goal", 9),
    ("libero_10", 3), ("libero_10", 4), ("libero_10", 8),
)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def stage(directory, target, scratch, name):
    """Upload a complete bundle and verify a separately downloaded copy."""
    bundle = Path(shutil.make_archive(str(scratch / name), "gztar", directory))
    uri = f"{target.rstrip('/')}/{bundle.name}"
    recovered = scratch / f"recovered-{bundle.name}"
    if target.startswith("gs://"):
        subprocess.run(["gcloud", "storage", "cp", "--if-generation-match=0",
                        str(bundle), uri], check=True, timeout=90)
        subprocess.run(["gcloud", "storage", "cp", uri, str(recovered)], check=True, timeout=90)
    else:
        destination = Path(uri)
        with destination.open("xb") as sink, bundle.open("rb") as source:
            shutil.copyfileobj(source, sink)
        shutil.copyfile(destination, recovered)
    if digest(bundle) != digest(recovered):
        raise RuntimeError(f"Recovery hash mismatch: {uri}")
    print(json.dumps({"artifact": uri, "sha256": digest(bundle)}), flush=True)


def execute(model, out, target, deadline, run_case, preserve, manifest=None):
    out.mkdir(parents=True)
    metadata = out / "metadata"
    metadata.mkdir()
    if manifest is not None:
        shutil.copyfile(manifest, metadata / "run.json")
    scratch = out / "staging"
    scratch.mkdir()
    cases = [{"suite": suite, "task": task, "trial": 0, "status": "unattempted"}
             for suite, task in CASES]
    write_json(metadata / "cases.json", cases)
    preserve(metadata, target, scratch, "planned")
    successful = False
    try:
        # Query 1 of spatial:0, then query 1 of object:0 if its endpoint is unavailable.
        aligned = False
        for case in cases:
            if deadline - time.time() <= 900:
                break
            key = (case["suite"], case["task"])
            name = f"{key[0]}-{key[1]}-0"
            location = out / name
            location.mkdir()
            forecast = key == CASES[0] or (key == ("libero_object", 0) and not aligned)
            case["status"] = "interrupted"
            write_json(location / "status.json", case)
            preserve(location, target, scratch, name + "-started")
            try:
                timeout = max(1, min(300, int(deadline - time.time()) - 900))
                run_case(model, key, location, timeout, forecast)
                result = json.loads((location / "episode.json").read_text())
                aligned |= result["forecast_status"] == "aligned"
                successful |= result["success"]
                case["status"] = "completed"
            except subprocess.CalledProcessError:
                case["status"] = "error"
                raise
            finally:
                write_json(location / "status.json", case)
                preserve(location, target, scratch, name)
    finally:
        write_json(metadata / "cases.json", cases)
        preserve(metadata, target, scratch, "final")
    if any(case["status"] != "completed" for case in cases) or not aligned or not successful:
        raise RuntimeError("Incomplete smoke deliverables")


def container_command(image, model, vae, assets, location, name):
    return [
        "docker", "run", "--rm", "--name", name, "--gpus", "all", "--network", "none",
        "--mount", f"type=bind,src={model},dst=/inputs/model,readonly",
        "--mount", f"type=bind,src={vae},dst=/inputs/vae.pth,readonly",
        "--mount", f"type=bind,src={assets},dst=/root/.cache/libero/assets,readonly",
        "--mount", f"type=bind,src={location},dst=/out",
        "--env", "SMOLWAM_WAN_VAE=/inputs/vae.pth", image,
    ]


def run_case(model, key, location, timeout, forecast, *, image, vae, assets):
    name = f"psl-{uuid.uuid4().hex}"
    command = container_command(image, model, vae, assets, location.resolve(), name)
    command += ["python", "/app/driver.py", "--model", "/inputs/model",
                "--suite", key[0], "--task", str(key[1]), "--out", "/out"]
    if forecast:
        command.append("--forecast")
    with (location / "evaluation.log").open("w") as log:
        try:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            subprocess.run(["docker", "rm", "-f", name], stdout=log, stderr=subprocess.STDOUT,
                           check=False, timeout=15)
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--vae", required=True, type=Path)
    parser.add_argument("--assets", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--target", required=True, help="Unique GCS prefix or pre-existing durable directory")
    parser.add_argument("--deadline", required=True, type=float, help="Provider deletion timestamp in Unix seconds")
    args = parser.parse_args()
    if "@sha256:" not in args.image:
        parser.error("--image must be an immutable image reference")
    worker = partial(run_case, image=args.image, vae=args.vae.resolve(), assets=args.assets.resolve())
    execute(str(Path(args.model).resolve()), args.out, args.target, args.deadline, worker, stage, manifest=args.manifest)


if __name__ == "__main__":
    main()
