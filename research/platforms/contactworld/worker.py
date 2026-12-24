"""Supervisor for the approved single allocation, using the existing immutable GCS receipts."""

import json
import os
from pathlib import Path
import subprocess
import time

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
    q1 = run.startswith("psl-cw-peg-q1-")
    start = int(os.environ["P1_DEADLINE"]) - (44 if q1 else 119) * 60
    cutoff = start + 90 * 60
    pre = start + 30 * 60
    remaining = 990 * 1024**2
    arms = ["preflight", "ff", "pc", "zero"]
    if q1:
        arms = ["a", "aa", "b", "bb", "c", "d", "guard"]
        cutoff = start + 37 * 60
        pre = start + 21 * 60
        bank = json.loads((root / "supervisor/bank.json").read_text())
        assert bank["passes"] == arms
        manifest = root / "execution-manifest.json"
        info = json.loads(manifest.read_text())
        info.update(
            protocol=bank["protocol"],
            passes=arms,
            scientific_objective="Q1 matched decisions",
            gross_budget_usd_equivalent=1.86 if run == "psl-cw-peg-q1-02" else 2.25,
            max_duration_minutes=44,
            steps=30,
            arms=arms,
            supervisor=os.environ["P1_BUNDLE_SHA"],
            source=bank["source"],
        )
        manifest.write_text(json.dumps(info))
    status = {a: "unattempted" for a in arms}

    def publish(path, label):
        nonlocal remaining
        rec = stage(
            path,
            target,
            root,
            label,
            cutoff + (300 if q1 else 1200),
            max_bytes=remaining,
        )
        remaining -= rec["bytes"]
        return rec

    def summary(label):
        p = root / ("state-" + label)
        p.mkdir()
        (p / "status.json").write_text(json.dumps(status))
        (p / "manifest.json").write_bytes(
            (root / "execution-manifest.json").read_bytes()
        )
        if q1 and label == "planned":
            (p / "bank.json").write_bytes((root / "supervisor/bank.json").read_bytes())
        publish(p, label)

    summary("planned")
    try:
        for index, arm in enumerate(arms):
            limit = pre if arm == "preflight" else cutoff
            if q1:
                if time.time() + 180 * (len(arms) - index) > cutoff or (
                    index == 0 and time.time() > start + 720
                ):
                    raise TimeoutError("Q1 remaining pass budget")
                limit = min(cutoff, time.time() + 180)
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
            if q1 and index:
                ref = root / ("b" if arm == "bb" else "a")
                command += ["-v", f"{ref}:/reference:ro"]
            command += [image, "bash", "/code/run.sh", "q1-" + arm if q1 else arm]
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
                if q1 and arm == "aa":
                    record = challenge(path / "challenge.json", run, pre)
                status[arm] = "completed"
            finally:
                rec = publish(path, arm)
            if q1 and remaining < (len(arms) - index - 1) * rec["bytes"] + 1024**2:
                raise RuntimeError("Projected artifact budget exceeded")
            if arm in ("preflight", "aa"):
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
