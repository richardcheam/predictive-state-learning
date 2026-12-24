"""One private CPU Batch task and independent exact-generation verification."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile

from plan import PROJECT, HERE, stamp_config_sha256

BUCKET = f"gs://{PROJECT}-p1-artifacts"
SDK = "gcr.io/google.com/cloudsdktool/google-cloud-cli@sha256:558671688c91ef65a29b78feccc09f33096aa976ff7b47d61c863e355469a583"
FIXTURE = b"psl batch synthetic input v1\n"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def output(data):
    return {"fixture": "psl-batch-v1", "bytes": len(data), "sha256": sha(data)}


def run_fixture(transfer, source, target, folder):
    incoming = folder / "input"
    transfer("get", source, incoming)
    data = incoming.read_bytes()
    if data != FIXTURE:
        raise ValueError("Synthetic input digest mismatch")
    result = folder / "result.json"
    result.write_text(json.dumps(output(data), sort_keys=True))
    generation = transfer("put", target + "/result.json", result)
    if not generation.isdecimal():
        raise ValueError("Missing result generation")
    receipt = folder / "receipt.json"
    receipt.write_text(
        json.dumps({"generation": generation, "sha256": sha(result.read_bytes())})
    )
    transfer("put", target + "/receipt.json", receipt)


def wait_for_cancellation(transfer, target, folder):
    import time

    started = folder / "started.json"
    started.write_text(json.dumps({"fixture": "psl-batch-cancel-v1", "started": True}))
    transfer("put", target + "/started.json", started)
    time.sleep(210)
    raise RuntimeError("Cancellation window elapsed")


def job(run, generation, *, cancel=False):
    if not re.fullmatch(r"psl-batch-probe-[a-z0-9-]{1,34}", run) or not re.fullmatch(
        r"[1-9][0-9]*", generation
    ):
        raise ValueError("Expected fixture run ID and exact generation")
    source = f"{BUCKET}/inputs/{run}/fixture.txt#{generation}"
    target = f"{BUCKET}/runs/{run}"
    helper = (
        (HERE.parent / "smolwam/object_storage.py")
        .read_text()
        .split('if __name__ == "__main__":')[0]
    )
    # Keep one executable body so Batch needs no mutable code object.
    import inspect

    code = "\n".join(
        [
            helper,
            "import hashlib, tempfile",
            f"FIXTURE={FIXTURE!r}",
            inspect.getsource(sha),
            inspect.getsource(output),
            inspect.getsource(run_fixture),
            "with tempfile.TemporaryDirectory() as folder:",
            f"    run_fixture(transfer, {source!r}, {target!r}, Path(folder))",
        ]
    )
    if cancel:
        code = "\n".join(
            [
                helper,
                "import tempfile",
                inspect.getsource(wait_for_cancellation),
                "with tempfile.TemporaryDirectory() as folder:",
                f"    wait_for_cancellation(transfer, {target!r}, Path(folder))",
            ]
        )
    spec = {
        "labels": {"psl-run": run, "psl-mode": "qualification"},
        "taskGroups": [
            {
                "taskCount": 1,
                "parallelism": 1,
                "taskSpec": {
                    "maxRunDuration": "300s",
                    "maxRetryCount": 0,
                    "computeResource": {"cpuMilli": 1000, "memoryMib": 1024},
                    "runnables": [
                        {
                            "environment": {
                                "variables": {
                                    "SSL_CERT_FILE": "/etc/ssl/certs/ca-certificates.crt"
                                }
                            },
                            "container": {
                                "imageUri": SDK,
                                "entrypoint": "/usr/lib/google-cloud-sdk/platform/bundledpythonunix/bin/python3",
                                "commands": ["-c", code],
                            },
                        }
                    ],
                },
            }
        ],
        "allocationPolicy": {
            "location": {"allowedLocations": ["regions/us-central1"]},
            "instances": [
                {
                    "policy": {
                        "machineType": "e2-standard-2",
                        "provisioningModel": "STANDARD",
                    }
                }
            ],
            "network": {
                "networkInterfaces": [
                    {
                        "network": f"projects/{PROJECT}/global/networks/psl-p1-vpc",
                        "subnetwork": f"projects/{PROJECT}/regions/us-central1/subnetworks/psl-p1-iowa",
                        "noExternalIpAddress": True,
                    }
                ]
            },
            "serviceAccount": {
                "email": f"psl-worker@{PROJECT}.iam.gserviceaccount.com"
            },
        },
        "logsPolicy": {"destination": "CLOUD_LOGGING"},
    }
    stamp_config_sha256(spec)
    return spec


def verify(run):
    job(run, "1")  # Validate the identifier before constructing object paths.
    base = f"{BUCKET}/runs/{run}"

    def read(uri, path):
        subprocess.run(
            ["gcloud", "storage", "cp", uri, str(path)], check=True, timeout=30
        )
        return path.read_bytes()

    generation = subprocess.check_output(
        [
            "gcloud",
            "storage",
            "objects",
            "describe",
            base + "/receipt.json",
            "--format=value(generation)",
        ],
        text=True,
        timeout=20,
    ).strip()
    if not generation.isdecimal():
        raise ValueError("Missing receipt generation")
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        receipt = json.loads(
            read(base + "/receipt.json#" + generation, root / "receipt.json")
        )
        if not receipt["generation"].isdecimal():
            raise ValueError("Missing result generation")
        raw = read(base + "/result.json#" + receipt["generation"], root / "result.json")
        if sha(raw) != receipt["sha256"] or json.loads(raw) != output(FIXTURE):
            raise ValueError("Independent verification failed")
        print(
            json.dumps({"receipt_generation": generation, **receipt, "verified": True})
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    source = sub.add_parser("input")
    source.add_argument("path", type=Path)
    render = sub.add_parser("job")
    render.add_argument("run")
    render.add_argument("generation")
    render.add_argument("--cancel-fixture", action="store_true")
    recover = sub.add_parser("verify")
    recover.add_argument("run")
    args = parser.parse_args()
    if args.action == "input":
        with args.path.open("xb") as stream:
            stream.write(FIXTURE)
    elif args.action == "job":
        print(
            json.dumps(
                job(args.run, args.generation, cancel=args.cancel_fixture), indent=2
            )
        )
    else:
        verify(args.run)
