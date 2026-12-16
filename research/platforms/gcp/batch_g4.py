"""Render-only G4 Batch zero-command preflight qualification spec. Never submits."""

import argparse
import json
import re

from plan import HERE, PROJECT, artifact


def g4_preflight_job(
    run: str,
    *,
    template_name: str | None = None,
    duration_seconds: int = 600,
    now=None,
) -> dict:
    if not re.fullmatch(r"psl-batch-g4-qual-[a-z0-9-]{1,30}", run):
        raise ValueError("Expected G4 qualification ID matching psl-batch-g4-qual-*")
    if not 180 <= duration_seconds <= 900:
        raise ValueError("Use a bounded 180-900 s preflight task timeout")
    if template_name is not None and not re.fullmatch(
        r"psl-tmpl-[a-z0-9-]{1,48}", template_name
    ):
        raise ValueError("Invalid instance template name")

    entry = artifact("taco", now=now)
    host = json.loads((HERE / "hosts.json").read_text())[entry["host"]]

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
            "psl-mode": "qualification-g4-nonstepping",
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
                            "environment": {
                                "variables": {
                                    "SSL_CERT_FILE": "/etc/ssl/certs/ca-certificates.crt",
                                    "TACO_NONSTEPPING": "1",
                                    "PSL_QUALIFICATION_ONLY": "1",
                                    "PSL_INPUT_URI": entry["input"],
                                    "PSL_INPUT_SHA256": entry["sha256"],
                                }
                            },
                            "container": {
                                "imageUri": entry["image"],
                                "entrypoint": "/bin/bash",
                                "commands": [entry["entrypoint"], "preflight"],
                            },
                        }
                    ],
                },
            }
        ],
        "allocationPolicy": {
            "location": {
                "allowedLocations": [f"zones/{zone}" for zone in host["zones"]]
            },
            "instances": [instance_spec],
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run")
    parser.add_argument("--template", dest="template_name", default=None)
    parser.add_argument("--duration-seconds", type=int, default=600)
    args = parser.parse_args()
    print(
        json.dumps(
            g4_preflight_job(
                args.run,
                template_name=args.template_name,
                duration_seconds=args.duration_seconds,
            ),
            indent=2,
        )
    )
