"""One private Taco session, two single-use rollouts and no restart."""

from pathlib import Path
import json, os, subprocess, time, stat
from session import stage
from recovery_gate import (
    challenge,
    release_record,
    release_uri,
    read_gcs_release,
    wait_for_release,
)


def execute(command, name, path, end, publish, arm):
    sent = set()
    with (path / "runtime.log").open("xb") as log:
        proc = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        try:
            n = 0
            while proc.poll() is None:
                if time.time() >= end:
                    raise TimeoutError(arm)
                try:
                    proc.wait(timeout=min(40, max(1, end - time.time())))
                except subprocess.TimeoutExpired:
                    snap = path.parent / f"part-{arm}-{n}"
                    snap.mkdir()
                    for file in (path / "events").glob("*.npz"):
                        if file.name not in sent and stat.S_ISREG(file.lstat().st_mode):
                            os.link(file, snap / file.name, follow_symlinks=False)
                            sent.add(file.name)
                    for file in path.glob("*.log"):
                        if stat.S_ISREG(file.lstat().st_mode):
                            with file.open("rb") as f:
                                f.seek(max(0, file.stat().st_size - 65536))
                                (snap / file.name).write_bytes(f.read(65536))
                    publish(snap, snap.name, min(end, time.time() + 19))
                    n += 1
            if proc.returncode:
                raise RuntimeError(f"{arm} exit {proc.returncode}")
        finally:
            if proc.poll() is None:
                subprocess.run(["docker", "kill", name], timeout=10)
                proc.wait(timeout=10)


def main():
    e = os.environ
    root = Path(e["P1_WORK"])
    run = e["P1_RUN"]
    target = e["P1_BUCKET"] + "/runs/" + run
    start = int(e["P1_DEADLINE"]) - 89 * 60
    final = start + 83 * 60
    remaining = 2000 * 1024**2
    arms = dict(preflight=40, firm=58, gentle=76)
    status = dict.fromkeys(arms, "unattempted")

    def publish(path, label, deadline=None):
        nonlocal remaining
        rec = stage(
            path,
            target,
            root,
            label,
            final if deadline is None else deadline,
            max_bytes=remaining,
        )
        remaining -= rec["bytes"]
        return rec

    def summary(label):
        p = root / ("state-" + label)
        p.mkdir()
        (p / "status.json").write_text(json.dumps(status))
        (p / "manifest.json").write_text(
            json.dumps(
                {
                    k: v
                    for k, v in e.items()
                    if k
                    in (
                        "P1_IMAGE",
                        "P1_RUN",
                        "P1_INPUTS",
                        "P1_INPUTS_SHA",
                        "P1_BUNDLE",
                        "P1_BUNDLE_SHA",
                        "P1_DEADLINE",
                    )
                }
            )
        )
        publish(p, label)

    summary("planned")
    try:
        for i, (arm, minute) in enumerate(arms.items()):
            limit = start + minute * 60
            if time.time() > limit - 90:
                raise TimeoutError(arm)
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
                "--hostname=localhost",
                "--security-opt=no-new-privileges",
                "--cap-drop=ALL",
                "--shm-size=8g",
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
                e["P1_IMAGE"],
                "bash",
                "/code/guest.sh",
                "preflight" if not i else str(i - 1),
            ]
            status[arm] = "interrupted"
            try:
                execute(command, name, path, limit - 75, publish, arm)
                if not i:
                    from taco_preflight import checker

                    checker(path / "compatibility.log")
                if i < 2:
                    record = challenge(path / "challenge.json", name, limit)
                status[arm] = "completed"
            finally:
                rec = publish(path, arm)
            if time.time() >= limit:
                raise TimeoutError(arm)
            if i < 2:
                if remaining < rec["bytes"] + 2**20:
                    raise RuntimeError("output reserve")
                token = subprocess.check_output(
                    ["gcloud", "auth", "print-access-token"], text=True, timeout=10
                ).strip()
                gate = release_uri(target + "-" + arm)
                wait_for_release(
                    lambda t: read_gcs_release(gate, token, t),
                    release_record(record, rec),
                    limit,
                )
    finally:
        final = min(final, time.time() + 60)
        summary("final")


if __name__ == "__main__":
    main()
