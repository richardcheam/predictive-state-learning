"""Supervisor for the approved single allocation, using the existing immutable GCS receipts."""

import json
import os
from pathlib import Path
import subprocess

from session import stage, run_container, time_budget
from recovery_gate import (
    challenge,
    release_record,
    release_uri,
    read_gcs_release,
    wait_for_release,
)


def main():
    root = Path(os.environ["P1_WORK"])
    run = os.environ["P1_RUN"]
    image = os.environ["P1_IMAGE"]
    target = os.environ["P1_BUCKET"] + "/runs/" + run
    start = int(os.environ["P1_DEADLINE"]) - 119 * 60
    cutoff = start + 90 * 60
    pre = start + 30 * 60
    remaining = 990 * 1024**2
    arms = ["preflight", "ff", "pc", "zero"]
    status = {a: "unattempted" for a in arms}

    def publish(path, label):
        nonlocal remaining
        rec = stage(path, target, root, label, cutoff + 1200, max_bytes=remaining)
        remaining -= rec["bytes"]
        return rec

    def summary(label):
        p = root / ("state-" + label)
        p.mkdir()
        (p / "status.json").write_text(json.dumps(status))
        (p / "manifest.json").write_bytes(
            (root / "execution-manifest.json").read_bytes()
        )
        publish(p, label)

    summary("planned")
    try:
        for arm in arms:
            limit = pre if arm == "preflight" else cutoff
            path = root / arm
            path.mkdir()
            name = run + "-" + arm
            command = [
                "docker",
                "run",
                "--rm",
                "--name",
                name,
                "--runtime=nvidia",
                "-e",
                "NVIDIA_VISIBLE_DEVICES=nvidia.com/gpu=all",
                "--network=none",
                "--security-opt=no-new-privileges",
                "--cap-drop=ALL",
                "-v",
                "/var/lib/nvidia/bin:/opt/nvidia-bin:ro",
                "-v",
                "/var/lib/nvidia/lib64:/opt/driver:ro",
                "-v",
                f"{root}/inputs:/inputs:ro",
                "-v",
                f"{root}/supervisor:/code:ro",
                "-v",
                f"{path}:/out",
            ]
            if arm in ("pc", "zero"):
                command += ["-v", f"{root}/ff:/reference:ro"]
            command += [image, "bash", "/code/run.sh", arm]
            status[arm] = "interrupted"
            try:
                run_container(
                    command,
                    name,
                    path / "runtime.log",
                    time_budget(limit, limit - start),
                )
                timing = json.loads((path / "timing.json").read_text())
                if arm == "preflight":
                    estimate = 2 * (
                        60 * max(timing["plan"])
                        + 90 * max(timing["step"])
                        + 3 * timing["elapsed"]
                    )
                    if estimate > cutoff - pre:
                        raise TimeoutError("Insufficient evaluation time")
                    record = challenge(path / "challenge.json", run, pre)
                status[arm] = "completed"
            finally:
                rec = publish(path, arm)
            if arm == "preflight":
                token = subprocess.check_output(
                    ["gcloud", "auth", "print-access-token"], text=True, timeout=10
                ).strip()
                gate = release_uri(target)
                wait_for_release(
                    lambda t: read_gcs_release(gate, token, t),
                    release_record(record, rec),
                    pre,
                )
    finally:
        summary("final")


if __name__ == "__main__":
    main()
