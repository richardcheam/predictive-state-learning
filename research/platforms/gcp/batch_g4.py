"""Render-only GPU Batch zero-command preflight qualification spec. Never submits."""

import argparse
import hashlib
import inspect
import json
import re
import tarfile

from batch_fixture import BUCKET, SDK
from plan import HERE, PROJECT, artifact

SDK_PYTHON = "/usr/lib/google-cloud-sdk/platform/bundledpythonunix/bin/python3"
SSL_CERT = "/etc/ssl/certs/ca-certificates.crt"


def _sha256_path(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        while True:
            chunk = stream.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _stage_taco_preflight(transfer, bundle_uri, bundle_sha, input_uri, input_sha, work_root):
    from pathlib import Path

    root = Path(work_root)
    code_dir = root / "code"
    inputs_dir = root / "inputs"
    out_dir = root / "out"
    for d in (root, code_dir, inputs_dir, out_dir):
        d.mkdir(parents=True, exist_ok=True)
    bundle_arc = root / "bundle.tar.gz"
    input_arc = root / "inputs.tar"
    transfer("get", bundle_uri, bundle_arc)
    if _sha256_path(bundle_arc) != bundle_sha:
        raise ValueError("TaCo bundle SHA-256 mismatch")
    with tarfile.open(bundle_arc, "r:*") as tf:
        tf.extractall(code_dir)
    transfer("get", input_uri, input_arc)
    if _sha256_path(input_arc) != input_sha:
        raise ValueError("TaCo inputs SHA-256 mismatch")
    with tarfile.open(input_arc, "r:*") as tf:
        tf.extractall(inputs_dir)


def _publish_taco_receipt(transfer, work_root, target_prefix):
    from pathlib import Path

    root = Path(work_root)
    out_dir = root / "out"
    archive = root / "preflight.tar.gz"
    with tarfile.open(archive, "w:gz") as tf:
        if out_dir.exists():
            tf.add(out_dir, arcname="out")
    digest = _sha256_path(archive)
    size = archive.stat().st_size
    generation = transfer("put", target_prefix + "/preflight.tar.gz", archive)
    receipt = root / "receipt.json"
    receipt.write_text(
        json.dumps(
            {
                "fixture": "psl-taco-g4-preflight-v1",
                "archive_generation": generation,
                "archive_bytes": size,
                "archive_sha256": digest,
            },
            sort_keys=True,
        )
    )
    transfer("put", target_prefix + "/receipt.json", receipt)


def _taco_g4_runnables(run: str, target_region: str, entry: dict) -> list[dict]:
    helper = (
        (HERE.parent / "smolwam/object_storage.py")
        .read_text()
        .split('if __name__ == "__main__":')[0]
    )
    host_work = f"/var/lib/psl-{run}"
    target_prefix = f"{BUCKET}/runs/{run}"
    stage_code = "\n".join(
        [
            helper,
            "import hashlib, tarfile",
            inspect.getsource(_sha256_path),
            inspect.getsource(_stage_taco_preflight),
            (
                f"_stage_taco_preflight(transfer, {entry['bundle']!r}, {entry['bundle_sha256']!r}, "
                f"{entry['input']!r}, {entry['sha256']!r}, '/mnt/disks/psl')"
            ),
        ]
    )
    publish_code = "\n".join(
        [
            helper,
            "import hashlib, json, tarfile",
            inspect.getsource(_sha256_path),
            inspect.getsource(_publish_taco_receipt),
            f"_publish_taco_receipt(transfer, '/mnt/disks/psl', {target_prefix!r})",
        ]
    )
    return [
        {
            "environment": {"variables": {"SSL_CERT_FILE": SSL_CERT}},
            "container": {
                "imageUri": SDK,
                "entrypoint": SDK_PYTHON,
                "commands": ["-c", stage_code],
                "volumes": [f"{host_work}:/mnt/disks/psl"],
            },
        },
        {
            "environment": {
                "variables": {
                    "SSL_CERT_FILE": SSL_CERT,
                    "TACO_NONSTEPPING": "1",
                    "PSL_QUALIFICATION_ONLY": "1",
                    "PSL_INPUT_URI": entry["input"],
                    "PSL_INPUT_SHA256": entry["sha256"],
                    "PSL_BUNDLE_URI": entry["bundle"],
                    "PSL_BUNDLE_SHA256": entry["bundle_sha256"],
                    "PSL_TARGET_REGION": target_region,
                    "NVIDIA_VISIBLE_DEVICES": "nvidia.com/gpu=all",
                }
            },
            "container": {
                "imageUri": entry["image"],
                "entrypoint": "/bin/bash",
                "commands": ["/code/guest.sh", "preflight"],
                "options": (
                    "--runtime=nvidia --network=none --hostname=localhost "
                    "--security-opt=no-new-privileges --cap-drop=ALL --shm-size=8g"
                ),
                "volumes": [
                    "/var/lib/nvidia/bin:/opt/nvidia-bin:ro",
                    "/var/lib/nvidia/lib64:/opt/driver:ro",
                    f"{host_work}/code:/code:ro",
                    f"{host_work}/inputs:/inputs:ro",
                    f"{host_work}/out:/out",
                ],
            },
        },
        {
            "alwaysRun": True,
            "environment": {"variables": {"SSL_CERT_FILE": SSL_CERT}},
            "container": {
                "imageUri": SDK,
                "entrypoint": SDK_PYTHON,
                "commands": ["-c", publish_code],
                "volumes": [f"{host_work}:/mnt/disks/psl"],
            },
        },
    ]


def gpu_preflight_job(
    profile: str,
    run: str,
    *,
    template_name: str | None = None,
    duration_seconds: int = 600,
    region: str | None = None,
    zones: list[str] | None = None,
    now=None,
) -> dict:
    if profile not in ("taco-g4", "smolwam-l4"):
        raise ValueError(f"Unsupported GPU qualification profile: {profile!r}")
    if not re.fullmatch(r"psl-batch-(g4|l4)-qual-[a-z0-9-]{1,28}", run):
        raise ValueError(
            "Expected GPU qualification ID matching psl-batch-(g4|l4)-qual-*"
        )
    if not 180 <= duration_seconds <= 900:
        raise ValueError("Use a bounded 180-900 s preflight task timeout")
    if template_name is not None and not re.fullmatch(
        r"psl-tmpl-[a-z0-9-]{1,48}", template_name
    ):
        raise ValueError("Invalid instance template name")

    hosts = json.loads((HERE / "hosts.json").read_text())
    host = hosts[profile]
    allowed_zones = zones or host["zones"]
    target_region = region or allowed_zones[0].rsplit("-", 1)[0]
    if not re.fullmatch(r"[a-z]+-[a-z]+[0-9]", target_region):
        raise ValueError(f"Invalid GCP region: {target_region!r}")
    for z in allowed_zones:
        if not z.startswith(target_region + "-"):
            raise ValueError(f"Zone {z!r} does not belong to region {target_region!r}")

    if profile == "taco-g4":
        entry = artifact("taco", now=now)
        runnables = _taco_g4_runnables(run, target_region, entry)
    else:
        # Non-stepping SmolWAM L4 preflight only: CUDA + bf16 + EGL check, no episode rollout.
        runnables = [
            {
                "environment": {
                    "variables": {
                        "SSL_CERT_FILE": SSL_CERT,
                        "PSL_QUALIFICATION_ONLY": "1",
                        "PSL_RENDER_BACKEND": "egl",
                        "PSL_TARGET_REGION": target_region,
                    }
                },
                "container": {
                    "imageUri": "us-central1-docker.pkg.dev/predictive-state-learning/psl-smolwam/smolwam@sha256:d8b5b908bd28d7edb3d31fd1a8124d38fc733118a97fe9146b70bcd7cf96f225",
                    "entrypoint": "/bin/bash",
                    "commands": [
                        "-c",
                        "python3 /opt/smolwam/preflight.py || python3 -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0), torch.cuda.is_bf16_supported())'",
                    ],
                },
            }
        ]

    if template_name is not None:
        instance_spec = {
            "instanceTemplate": f"projects/{PROJECT}/global/instanceTemplates/{template_name}"
        }
    else:
        # Requires manual COS driver/CDI verification before live submission.
        instance_spec = {
            "installGpuDrivers": False,
            "policy": {
                "machineType": host["machine"],
                "provisioningModel": host["provisioning"],
                "bootDisk": {"type": host["disk"], "sizeGb": str(host["disk_gb"])},
            },
        }

    return {
        "labels": {
            "psl-run": run,
            "psl-mode": f"qualification-{profile}-nonstepping",
        },
        "taskGroups": [
            {
                "taskCount": 1,
                "parallelism": 1,
                "taskSpec": {
                    "maxRunDuration": f"{duration_seconds}s",
                    "maxRetryCount": 0,
                    "runnables": runnables,
                },
            }
        ],
        "allocationPolicy": {
            "location": {"allowedLocations": [f"zones/{zone}" for zone in allowed_zones]},
            "instances": [instance_spec],
            "network": {
                "networkInterfaces": [
                    {
                        "network": f"projects/{PROJECT}/global/networks/psl-p1-vpc",
                        "subnetwork": f"projects/{PROJECT}/regions/{target_region}/subnetworks/psl-p1-iowa"
                        if target_region == "us-central1"
                        else f"projects/{PROJECT}/regions/{target_region}/subnetworks/psl-p1-{target_region}",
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


def g4_preflight_job(
    run: str,
    *,
    template_name: str | None = None,
    duration_seconds: int = 600,
    now=None,
) -> dict:
    return gpu_preflight_job(
        "taco-g4",
        run,
        template_name=template_name,
        duration_seconds=duration_seconds,
        now=now,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run")
    parser.add_argument(
        "--profile", choices=("taco-g4", "smolwam-l4"), default="taco-g4"
    )
    parser.add_argument("--template", dest="template_name", default=None)
    parser.add_argument("--duration-seconds", type=int, default=600)
    parser.add_argument("--region", default=None)
    parser.add_argument("--zones", nargs="*", default=None)
    args = parser.parse_args()
    print(
        json.dumps(
            gpu_preflight_job(
                args.profile,
                args.run,
                template_name=args.template_name,
                duration_seconds=args.duration_seconds,
                region=args.region,
                zones=args.zones,
            ),
            indent=2,
        )
    )