"""Supervise the smoke cases and stage immutable artifact bundles."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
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


def time_budget(deadline, ceiling):
    remaining = int(deadline - time.time())
    if remaining < 1:
        raise TimeoutError("Artifact or execution deadline reached")
    return min(ceiling, remaining)


class ArtifactBudgetExceeded(RuntimeError):
    pass


P2_ARTIFACT_BYTES = 1024**3
P2_RESERVE_BYTES = 32 * 1024**2
P2_ESSENTIAL_FILES = ("episode.json", "trace.json", "queries.json", "status.json", "evaluation.log",
                      "p2-preflight.json", "p2-manifest.json", "preflight.log")


def preserve_p2_essentials(source, scratch, name, publish, deadline):
    """Preserve small diagnostic records after an oversize stop, when possible."""
    location = scratch / f"{name}-essential"
    location.mkdir()
    for filename in P2_ESSENTIAL_FILES:
        path = source / filename
        if path.is_file():
            shutil.copyfile(path, location / filename)
    return publish(location, f"{name}-essential", deadline)


def stage(directory, target, scratch, name, deadline, *, max_bytes=None):
    """Preserve a bundle, restore it, then publish its immutable receipt."""
    bundle = scratch / f"{name}.tar.gz"
    subprocess.run(["tar", "-czf", str(bundle), "-C", str(directory), "."],
                   check=True, timeout=time_budget(deadline, 60), env={**os.environ, "LC_ALL": "C"})
    if max_bytes is not None and bundle.stat().st_size > max_bytes:
        raise ArtifactBudgetExceeded(f"Portable artifact budget exceeded: {name}")
    uri = f"{target.rstrip('/')}/{bundle.name}"
    recovered = scratch / f"recovered-{bundle.name}"
    receipt_path = scratch / f"{name}.receipt.json"

    def cloud(method, uri, path):
        return subprocess.check_output(
            [sys.executable, str(Path(__file__).with_name("object_storage.py")), method, uri, str(path)],
            text=True, timeout=time_budget(deadline, 90),
        ).strip()

    try:
        if target.startswith("gs://"):
            generation = cloud("put", uri, bundle)
            if not generation.isdecimal():
                raise RuntimeError(f"No object generation returned: {uri}")
            cloud("get", f"{uri}#{generation}", recovered)
        else:
            generation = None
            with Path(uri).open("xb") as sink, bundle.open("rb") as source:
                shutil.copyfileobj(source, sink)
            shutil.copyfile(uri, recovered)
        checksum = digest(bundle)
        if checksum != digest(recovered):
            raise RuntimeError(f"Recovery hash mismatch: {uri}")
        receipt = {"artifact": uri, "sha256": checksum, "bytes": bundle.stat().st_size,
                   "generation": generation}
        write_json(receipt_path, receipt)
        receipt_uri = f"{target.rstrip('/')}/{receipt_path.name}"
        if generation:
            cloud("put", receipt_uri, receipt_path)
        else:
            with Path(receipt_uri).open("xb") as sink, receipt_path.open("rb") as source:
                shutil.copyfileobj(source, sink)
        return receipt
    except Exception as error:
        raise RuntimeError(f"Artifact publication or recovery failed: {uri}") from error


def execute(model, out, target, deadline, run_case, preserve, manifest=None, preflight=None,
            release_gate=None, *, probe=False, p2=False, timing=None):
    selected_cases = (("storage_fixture", 0),) if probe else CASES
    start_reserve, execution_reserve, publication_reserve, episode_upload_reserve = (
        (180, 150, 120, 90) if probe else (1440, 1140, 900, 420)
    )
    if p2:
        from p2_capture import CASES as P2_CASES

        start_reserve, execution_reserve, publication_reserve, episode_upload_reserve = (600, 540, 420, 360)
    else:
        P2_CASES = [(suite, task, 0) for suite, task in selected_cases]
    out.mkdir(parents=True)
    metadata = out / "metadata"
    metadata.mkdir()
    if manifest is not None:
        shutil.copyfile(manifest, metadata / "run.json")
    scratch = out / "staging"
    scratch.mkdir()
    cases = [{"suite": suite, "task": task, "trial": trial, "status": "unattempted"}
             for suite, task, trial in P2_CASES]
    write_json(metadata / "cases.json", cases)
    receipts = []

    def publish(path, name, limit):
        receipt = preserve(path, target, scratch, name, limit)
        if receipt is not None:
            receipts.append(receipt)
        return receipt

    publish(metadata, "planned", min(deadline - publication_reserve, time.time() + 240))
    successful = False
    aligned = False
    try:
        if preflight is not None:
            location = out / "preflight"
            location.mkdir()
            try:
                preflight(location, time_budget(deadline - execution_reserve, 300))
            finally:
                try:
                    receipt = publish(location, "preflight", min(deadline - publication_reserve, time.time() + 240))
                except ArtifactBudgetExceeded:
                    if p2:
                        preserve_p2_essentials(location, scratch, "preflight", publish,
                                               min(deadline - 120, time.time() + 90))
                    raise
            if release_gate is not None:
                release_gate(location, receipt)
        for index, case in enumerate(cases):
            if p2 and (timing["case_seconds"] * (len(cases) - index) + start_reserve
                       > deadline - time.time()):
                break
            if deadline - time.time() < start_reserve:
                break
            key = (case["suite"], case["task"])
            if p2:
                key = (*key, case["trial"])
            name = f"{key[0]}-{key[1]}-{case['trial']}"
            location = out / name
            location.mkdir()
            forecast = key == CASES[0] or (key == ("libero_object", 0) and not aligned)
            write_json(location / "status.json", {**case, "status": "starting"})
            publish(location, name + "-started", min(deadline - execution_reserve, time.time() + 120))
            if deadline - time.time() <= execution_reserve:
                break
            case["status"] = "interrupted"
            try:
                case_start = time.monotonic()
                timeout = timing["case_seconds"] if p2 else 300
                run_case(model, key, location, time_budget(deadline - execution_reserve, timeout), forecast)
                result = json.loads((location / "episode.json").read_text())
                if (result["suite"], result["task"], result["trial"]) != (key if p2 else (*key, 0)):
                    raise ValueError("Unexpected episode identity")
                if not isinstance(result["success"], bool) or not (location / "rollout.mp4").is_file():
                    raise ValueError("Incomplete episode output")
                if p2 and not all((location / name).is_file() for name in ("trace.json", "queries.json")):
                    raise ValueError("Missing P2 diagnostic records")
                aligned |= result["forecast_status"] == "aligned"
                successful |= result["success"]
                case["status"] = "completed"
            except (subprocess.CalledProcessError, ValueError, OSError, KeyError):
                case["status"] = "error"
                raise
            finally:
                write_json(location / "status.json", case)
                try:
                    publish(location, name, min(deadline - episode_upload_reserve, time.time() + 240))
                except ArtifactBudgetExceeded:
                    case["artifact_status"] = "budget_exceeded"
                    if p2:
                        try:
                            preserve_p2_essentials(location, scratch, name, publish,
                                                   min(deadline - 120, time.time() + 90))
                        except (RuntimeError, OSError, subprocess.SubprocessError) as error:
                            case["diagnostic_recovery_error"] = str(error)
                    raise
                except Exception:
                    case["artifact_status"] = "publication_failed"
                    raise
                case["artifact_status"] = "verified"
            if p2:
                timing["case_seconds"] = max(timing["case_seconds"], int(time.monotonic() - case_start) + 1)
    finally:
        write_json(metadata / "cases.json", cases)
        write_json(metadata / "receipts.json", receipts)
        publish(metadata, "final", min(deadline - 120, time.time() + 240))

    if any(case["status"] != "completed" for case in cases) or (not p2 and (not aligned or not successful)):
        raise RuntimeError("Incomplete smoke deliverables")


def container_command(image, model, vae, assets, location, name, *, cos=False, graphics_args=()):
    gpu_args = (["--runtime=nvidia", "--env", "NVIDIA_VISIBLE_DEVICES=nvidia.com/gpu=all"]
                if cos else ["--gpus", "all"])
    return [
        "docker", "run", "--rm", "--name", name, *gpu_args, "--network", "none", *graphics_args,
        "--mount", f"type=bind,src={model},dst=/inputs/model,readonly",
        "--mount", f"type=bind,src={vae},dst=/inputs/vae.pth,readonly",
        "--mount", f"type=bind,src={assets},dst=/root/.cache/libero/assets,readonly",
        "--mount", f"type=bind,src={location},dst=/out",
        "--env", "SMOLWAM_WAN_VAE=/inputs/vae.pth", image,
    ]


def run_case(model, key, location, timeout, forecast, *, image, vae, assets, cos=False, graphics_args=(), p2=False, p2_control=False):
    name = f"psl-{uuid.uuid4().hex}"
    command = container_command(image, model, vae, assets, location.resolve(), name, cos=cos, graphics_args=graphics_args)
    driver_path = "/app/driver.py"
    if p2 or p2_control:
        command[-1:-1] = ["--mount", f"type=bind,src={Path(__file__).parent},dst=/psl,readonly"]
        driver_path = "/psl/driver.py"
    command += ["python", driver_path, "--model", "/inputs/model",
                "--suite", key[0], "--task", str(key[1]), "--out", "/out"]
    if p2:
        command += ["--p2", "--trial", str(key[2])]
    if p2_control:
        command.append("--p2-control")
    if forecast:
        command.append("--forecast")
    run_container(command, name, location / "evaluation.log", timeout)


def run_container(command, name, log_file, timeout):
    with log_file.open("w") as log:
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
    parser.add_argument("--run-id", help="Enables the required independent GCS restore gate on COS")
    parser.add_argument("--diagnose-graphics", action="store_true")
    parser.add_argument("--p2", action="store_true")
    parser.add_argument("--branching", action="store_true")
    parser.add_argument("--branching-g4-reference", type=Path)
    parser.add_argument("--probe-fixtures", type=Path)
    parser.add_argument("--deadline", required=True, type=float, help="Provider deletion timestamp in Unix seconds")
    args = parser.parse_args()
    if args.branching_g4_reference and not args.branching:
        parser.error("A G4 engineering reference requires the branching mode")
    if "@sha256:" not in args.image:
        parser.error("--image must be an immutable image reference")
    if args.probe_fixtures and not (args.run_id or "").startswith("psl-cos-probe-"):
        parser.error("--probe-fixtures requires an isolated psl-cos-probe run ID")
    if args.diagnose_graphics and (not args.run_id or args.probe_fixtures):
        parser.error("--diagnose-graphics requires a live GPU run")
    if args.p2 and (not args.diagnose_graphics or not (args.run_id or "").startswith("psl-p2a-")
                    or not 0 < args.deadline - time.time() <= 3540):
        parser.error("P2 requires headless graphics preflight and a 59-minute or shorter deadline")
    if args.branching and (args.p2 or args.probe_fixtures or not args.diagnose_graphics
                           or not (args.run_id or "").startswith("psl-branch-")):
        parser.error("Branching requires its own live headless recovery path")
    model = str(Path(args.model).resolve())
    vae = args.vae.resolve()
    assets = args.assets.resolve()
    graphics_args = ()
    timing = {}
    manifest_path = None
    remaining_bytes = P2_ARTIFACT_BYTES - P2_RESERVE_BYTES
    diagnostic_bytes = 8 * 1024**2

    def worker(model, key, location, timeout, forecast):
        run_case(model, key, location, timeout, forecast, image=args.image, vae=vae, assets=assets,
                 cos=bool(args.run_id), graphics_args=graphics_args, p2=args.p2)
        if args.p2:
            record = json.loads((location / "episode.json").read_text())
            manifest = json.loads(manifest_path.read_text())["cases"]
            expected, = [r for r in manifest if (r["task"], r["trial"]) == key[1:]]
            if record["selected_state_sha256"] != expected["state_sha256"]:
                raise ValueError("Selected state differs from verified preflight manifest")

    def preflight(location, timeout, configuration=None):
        if args.probe_fixtures:
            for name in ("primary_image.png", "wrist_image.png", "sample_forecast.png"):
                shutil.copyfile(args.probe_fixtures / name, location / name)
            return
        name = f"psl-{uuid.uuid4().hex}"
        command = container_command(args.image, model, args.vae.resolve(), args.assets.resolve(),
                                    location.resolve(), name, cos=bool(args.run_id),
                                    graphics_args=graphics_args if configuration is None else configuration)
        run_container([*command, "python", "/app/preflight.py"], name, location / "preflight.log", timeout)

    def release_gate(location, receipt):
        from recovery_gate import read_gcs_release, release_record, release_uri, wait_for_release

        record = json.loads((location / "challenge.json").read_text())
        token = subprocess.check_output(["gcloud", "auth", "print-access-token"],
                                        text=True, timeout=time_budget(record["expires"], 15)).strip()
        uri = release_uri(args.target)
        wait_for_release(lambda timeout: read_gcs_release(uri, token, timeout),
                         release_record(record, receipt), record["expires"])

    def gated_preflight(location, timeout):
        nonlocal graphics_args, manifest_path
        from recovery_gate import challenge

        if args.diagnose_graphics:
            from graphics import diagnose

            graphics_args = diagnose(args.image, model, vae, assets, args.out.parent, args.target,
                                     args.deadline, reserve=2700 if args.p2 else 5400)
            timeout = time_budget(args.deadline - (540 if args.p2 else 1140), 300)
        preflight(location, timeout)
        if args.p2:
            from p2_preflight import check

            timing.update(check(args, model, vae, assets, location, graphics_args, preserve))
            manifest_path = location / "p2-manifest.json"
        challenge(location / "challenge.json", args.run_id,
                  min(args.deadline - (180 if args.probe_fixtures else 600 if args.p2 else 1440), time.time() + 600))

    if args.run_id:
        from recovery_gate import release_uri
        release_uri(args.target)
        if args.target.rsplit("/", 1)[-1] != args.run_id:
            parser.error("--run-id must match the target prefix")
    if args.branching:
        from branching_job import execute_branching

        return execute_branching(args, model, vae, assets, preflight, release_gate)

    def fixture_episode(model, key, location, timeout, forecast):
        shutil.copyfile(args.probe_fixtures / "rollout.mp4", location / "rollout.mp4")
        write_json(location / "episode.json", {
            "suite": key[0], "task": key[1], "trial": 0, "success": True,
            "forecast_status": "aligned", "synthetic": True,
        })

    def preserve(location, target, scratch, name, deadline):
        nonlocal remaining_bytes, diagnostic_bytes
        if not args.p2:
            return stage(location, target, scratch, name, deadline)
        if name == "final":
            return stage(location, target, scratch, name, deadline, max_bytes=1024**2)
        essential = name.endswith("-essential")
        receipt = stage(location, target, scratch, name, deadline,
                        max_bytes=diagnostic_bytes if essential else remaining_bytes)
        if essential:
            diagnostic_bytes -= receipt["bytes"]
        else:
            remaining_bytes -= receipt["bytes"]
        return receipt

    execute(model, args.out, args.target, args.deadline, fixture_episode if args.probe_fixtures else worker, preserve,
            manifest=args.manifest,
            preflight=gated_preflight if args.run_id else preflight,
            release_gate=release_gate if args.run_id else None, probe=bool(args.probe_fixtures), p2=args.p2, timing=timing)


if __name__ == "__main__":
    main()
