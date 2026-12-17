"""Read-only GCP and Google Drive archival readiness inspector."""

import argparse
from datetime import datetime, timezone
import json
import subprocess
import sys

from plan import PROJECT, artifact, check_remote

EXPECTED_ENABLED_APIS = (
    "batch.googleapis.com",
    "compute.googleapis.com",
    "storage.googleapis.com",
    "artifactregistry.googleapis.com",
    "logging.googleapis.com",
    "drive.googleapis.com",
    "workflows.googleapis.com",
)
EXPECTED_HELD_APIS = (
    "developerknowledge.googleapis.com",
)
WORKER_SA = f"psl-worker@{PROJECT}.iam.gserviceaccount.com"
SUBNET_REGION = "us-central1"
SUBNET_NAME = "psl-p1-iowa"
DRIVE_ROOT_FOLDER = "predictive-state-learning"


def _default_run(cmd: list[str]) -> str:
    return subprocess.check_output(cmd, text=True, timeout=45)


def evaluate_readiness(
    *,
    run=None,
    now=None,
    skip_remote_artifact: bool = False,
    remote_checker=None,
) -> dict:
    exec_cmd = run or _default_run
    now = now or datetime.now(timezone.utc)

    inventory_queries = {
        "instances": ["gcloud", "compute", "instances", "list", "--project=" + PROJECT, "--limit=20", "--format=json", "--quiet"],
        "disks": ["gcloud", "compute", "disks", "list", "--project=" + PROJECT, "--limit=20", "--format=json", "--quiet"],
        "migs": ["gcloud", "compute", "instance-groups", "managed", "list", "--project=" + PROJECT, "--limit=20", "--format=json", "--quiet"],
        "templates": ["gcloud", "compute", "instance-templates", "list", "--project=" + PROJECT, "--limit=20", "--format=json", "--quiet"],
        "batch_jobs": ["gcloud", "batch", "jobs", "list", "--project=" + PROJECT, "--limit=20", "--format=json", "--quiet"],
        "pending_compute_ops": ["gcloud", "compute", "operations", "list", "--project=" + PROJECT, "--filter=status!=DONE", "--limit=20", "--format=json", "--quiet"],
        "workflows": ["gcloud", "workflows", "list", "--location=" + SUBNET_REGION, "--project=" + PROJECT, "--limit=20", "--format=json", "--quiet"],
    }
    inventories = {}
    for key, argv in inventory_queries.items():
        items = json.loads(exec_cmd(argv))
        inventories[key] = len(items)
    clean_inventories = all(count == 0 for count in inventories.values())

    subnet = json.loads(
        exec_cmd(
            [
                "gcloud",
                "compute",
                "networks",
                "subnets",
                "describe",
                SUBNET_NAME,
                "--region=" + SUBNET_REGION,
                "--project=" + PROJECT,
                "--format=json",
                "--quiet",
            ]
        )
    )
    private_google_access = bool(subnet.get("privateIpGoogleAccess"))

    worker = json.loads(
        exec_cmd(
            [
                "gcloud",
                "iam",
                "service-accounts",
                "describe",
                WORKER_SA,
                "--project=" + PROJECT,
                "--format=json",
                "--quiet",
            ]
        )
    )
    worker_enabled = worker.get("email") == WORKER_SA and not bool(
        worker.get("disabled", False)
    )

    enabled_raw = exec_cmd(
        [
            "gcloud",
            "services",
            "list",
            "--enabled",
            "--project=" + PROJECT,
            "--format=value(config.name)",
            "--quiet",
        ]
    )
    enabled_set = {line.strip() for line in enabled_raw.splitlines() if line.strip()}
    missing_apis = [api for api in EXPECTED_ENABLED_APIS if api not in enabled_set]
    unexpected_enabled_held = [api for api in EXPECTED_HELD_APIS if api in enabled_set]

    entry = artifact("taco", now=now)
    artifact_ok = True
    if not skip_remote_artifact:
        checker = remote_checker or check_remote
        checker(entry)

    drive_about = json.loads(exec_cmd(["rclone", "about", "psl-gdrive:", "--json"]))
    drive_lsd = exec_cmd(["rclone", "lsd", "psl-gdrive:"])
    drive_dirs = [
        line.split()[-1] for line in drive_lsd.splitlines() if line.strip()
    ]
    drive_isolated = drive_dirs == [DRIVE_ROOT_FOLDER]

    passed = (
        clean_inventories
        and private_google_access
        and worker_enabled
        and not missing_apis
        and not unexpected_enabled_held
        and artifact_ok
        and drive_isolated
    )

    return {
        "project": PROJECT,
        "clean_inventories": clean_inventories,
        "inventories": inventories,
        "private_google_access": private_google_access,
        "worker_enabled": worker_enabled,
        "missing_expected_apis": missing_apis,
        "unexpected_held_apis": unexpected_enabled_held,
        "taco_artifact_valid": artifact_ok,
        "taco_artifact_expires": entry["expires"],
        "drive_total_bytes": drive_about.get("total"),
        "drive_free_bytes": drive_about.get("free"),
        "drive_top_level_dirs": drive_dirs,
        "drive_isolated": drive_isolated,
        "passed": passed,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-remote-artifact", action="store_true")
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()
    report = evaluate_readiness(skip_remote_artifact=args.skip_remote_artifact)
    print(json.dumps(report, indent=2))
    if args.strict and not report["passed"]:
        sys.exit(1)
