"""Render-only GPU Batch zero-command preflight qualification spec. Never submits."""

import argparse
import json
import re

from plan import HERE, PROJECT, artifact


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
        image_uri = entry["image"]
        entrypoint = "/bin/bash"
        commands = [entry["entrypoint"], "preflight"]
        env_vars = {
            "SSL_CERT_FILE": "/etc/ssl/certs/ca-certificates.crt",
            "TACO_NONSTEPPING": "1",
            "PSL_QUALIFICATION_ONLY": "1",
            "PSL_INPUT_URI": entry["input"],
            "PSL_INPUT_SHA256": entry["sha256"],
            "PSL_TARGET_REGION": target_region,
        }
    else:
        # Non-stepping SmolWAM L4 preflight only: CUDA + bf16 + EGL check, no episode rollout.
        image_uri = "us-central1-docker.pkg.dev/predictive-state-learning/psl-smolwam/smolwam@sha256:d8b5b908bd28d7edb3d31fd1a8124d38fc733118a97fe9146b70bcd7cf96f225"
        entrypoint = "/bin/bash"
        commands = [
            "-c",
            "python3 /opt/smolwam/preflight.py || python3 -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0), torch.cuda.is_bf16_supported())'",
        ]
        env_vars = {
            "SSL_CERT_FILE": "/etc/ssl/certs/ca-certificates.crt",
            "PSL_QUALIFICATION_ONLY": "1",
            "PSL_RENDER_BACKEND": "egl",
            "PSL_TARGET_REGION": target_region,
        }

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
                    "runnables": [
                        {
                            "environment": {"variables": env_vars},
                            "container": {
                                "imageUri": image_uri,
                                "entrypoint": entrypoint,
                                "commands": commands,
                            },
                        }
                    ],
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
