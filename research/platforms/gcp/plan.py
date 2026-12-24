"""Render native development VM commands. No submission or mutation."""

import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import re
import shlex
import subprocess

HERE = Path(__file__).resolve().parent
PROJECT = "predictive-state-learning"

# Dated Iowa (us-central1) list-rate estimates in USD (zero credit offset).
# Always reprice against live console/billing SKUs before owner spending approval.
LIST_RATES_USD = {
    "taco-g4": {
        "vm_hourly": 1.80,  # g4-standard-48 Spot (~$0.45 per 15 min)
        "disk_gb_month": 0.14,  # hyperdisk-balanced capacity + provisioned IOPS/throughput
    },
    "smolwam-l4": {
        "vm_hourly": 0.706832276,  # g2-standard-4 on-demand / DWS fallback
        "disk_gb_month": 0.10,  # pd-balanced
    },
    "e2-standard-2": {
        "vm_hourly": 0.06701142,  # Iowa on-demand CPU
        "disk_gb_month": 0.10,  # pd-balanced
    },
}
EGRESS_USD_PER_GIB = 0.12


def artifact(name, now=None):
    entry = json.loads((HERE / "artifacts.json").read_text())[name]
    now = now or datetime.now(timezone.utc)
    expiry = datetime.fromisoformat(entry["expires"].replace("Z", "+00:00"))
    if now >= expiry:
        raise ValueError("Artifact retention expired")
    if not (
        re.fullmatch(r"[a-z0-9./-]+@sha256:[a-f0-9]{64}", entry["image"])
        and re.fullmatch(r"gs://[a-z0-9._/-]+#[1-9][0-9]*", entry["input"])
        and re.fullmatch(r"[a-f0-9]{64}", entry["sha256"])
    ):
        raise ValueError("Expected digest and exact generation")
    if "bundle" in entry:
        if not (
            re.fullmatch(r"gs://[a-z0-9._/-]+#[1-9][0-9]*", entry["bundle"])
            and re.fullmatch(r"[a-f0-9]{64}", entry.get("bundle_sha256", ""))
        ):
            raise ValueError("Expected exact bundle generation and SHA-256")
    return entry


def stamp_config_sha256(spec: dict) -> str:
    """Attach a deterministic SHA-256 over the non-label Batch job configuration."""
    canonical = {k: v for k, v in spec.items() if k != "labels"}
    digest = hashlib.sha256(
        json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    labels = dict(spec.get("labels") or {})
    labels.pop("psl-config-sha256", None)
    labels["psl-config-sha256-0"] = digest[:32]
    labels["psl-config-sha256-1"] = digest[32:]
    spec["labels"] = labels
    return digest


def check_remote(entry):
    def describe(argv):
        return json.loads(
            subprocess.check_output(
                ["gcloud", *argv, "--project", PROJECT, "--format=json", "--quiet"],
                timeout=45,
            )
        )

    describe(["artifacts", "docker", "images", "describe", entry["image"]])
    obj = describe(["storage", "objects", "describe", entry["input"]])
    if (
        str(obj["generation"]) != entry["input"].rsplit("#", 1)[1]
        or int(obj["size"]) != entry["bytes"]
    ):
        raise ValueError("Object generation or size differs")
    if "bundle" in entry:
        bundle_obj = describe(["storage", "objects", "describe", entry["bundle"]])
        if (
            str(bundle_obj["generation"]) != entry["bundle"].rsplit("#", 1)[1]
            or int(bundle_obj["size"]) != entry["bundle_bytes"]
        ):
            raise ValueError("Bundle generation or size differs")


def create(profile, zone, name, minutes, now=None):
    host = json.loads((HERE / "hosts.json").read_text())[profile]
    if zone not in host["zones"] or not re.fullmatch(r"psl-dev-[a-z0-9-]{1,48}", name):
        raise ValueError("Invalid zone or development instance ID")
    if not 5 <= minutes <= 90:
        raise ValueError("Use a bounded 5–90 minute development window")
    deadline = (now or datetime.now(timezone.utc)) + timedelta(minutes=minutes - 1)
    args = [
        "gcloud",
        "compute",
        "instances",
        "create",
        name,
        "--project=" + PROJECT,
        "--zone=" + zone,
        "--machine-type=" + host["machine"],
        "--provisioning-model=" + host["provisioning"],
        "--image=cos-125-19216-903-17",
        "--image-project=cos-cloud",
        "--network-interface=subnet=psl-p1-iowa,nic-type="
        + host["nic"]
        + ",no-address",
        "--boot-disk-size=" + str(host["disk_gb"]) + "GB",
        "--boot-disk-type=" + host["disk"],
        "--boot-disk-auto-delete",
        "--service-account=psl-worker@" + PROJECT + ".iam.gserviceaccount.com",
        "--scopes=cloud-platform",
        "--maintenance-policy=TERMINATE",
        "--no-restart-on-failure",
        "--termination-time=" + deadline.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "--instance-termination-action=DELETE",
        "--labels=psl-mode=development",
        "--metadata=enable-oslogin=TRUE,block-project-ssh-keys=TRUE,serial-port-enable=FALSE",
        "--metadata-from-file=startup-script=" + str(HERE / "dev_startup.sh"),
    ]
    if "iops" in host:
        args += [
            "--boot-disk-provisioned-iops=" + str(host["iops"]),
            "--boot-disk-provisioned-throughput=" + str(host["throughput"]),
        ]
    return args


def template(profile, name):
    host = json.loads((HERE / "hosts.json").read_text())[profile]
    if not re.fullmatch(r"psl-tmpl-[a-z0-9-]{1,48}", name):
        raise ValueError("Invalid instance template ID")
    args = [
        "gcloud",
        "compute",
        "instance-templates",
        "create",
        name,
        "--project=" + PROJECT,
        "--machine-type=" + host["machine"],
        "--provisioning-model=" + host["provisioning"],
        "--image=cos-125-19216-903-17",
        "--image-project=cos-cloud",
        "--network-interface=subnet=psl-p1-iowa,nic-type="
        + host["nic"]
        + ",no-address",
        "--boot-disk-size=" + str(host["disk_gb"]) + "GB",
        "--boot-disk-type=" + host["disk"],
        "--boot-disk-auto-delete",
        "--service-account=psl-worker@" + PROJECT + ".iam.gserviceaccount.com",
        "--scopes=cloud-platform",
        "--maintenance-policy=TERMINATE",
        "--no-restart-on-failure",
        "--labels=psl-profile=" + profile,
        "--metadata=enable-oslogin=TRUE,block-project-ssh-keys=TRUE,serial-port-enable=FALSE",
        "--metadata-from-file=startup-script=" + str(HERE / "dev_startup.sh"),
    ]
    if "iops" in host:
        args += [
            "--boot-disk-provisioned-iops=" + str(host["iops"]),
            "--boot-disk-provisioned-throughput=" + str(host["throughput"]),
        ]
    return args


def estimate_cost(
    profile: str,
    minutes: int,
    *,
    egress_gib: float = 0.0,
    overhead_factor: float = 1.35,
) -> dict:
    if profile not in LIST_RATES_USD:
        raise ValueError(f"Unsupported cost profile: {profile!r}")
    if minutes <= 0 or egress_gib < 0 or overhead_factor < 1.0:
        raise ValueError("Minutes must be > 0, egress_gib >= 0, overhead_factor >= 1.0")
    hosts = json.loads((HERE / "hosts.json").read_text())
    disk_gb = hosts[profile]["disk_gb"] if profile in hosts else 30
    rates = LIST_RATES_USD[profile]
    hours = minutes / 60.0
    vm_usd = rates["vm_hourly"] * hours
    disk_usd = disk_gb * rates["disk_gb_month"] * (hours / (30.0 * 24.0))
    egress_usd = egress_gib * EGRESS_USD_PER_GIB
    subtotal = vm_usd + disk_usd + egress_usd
    gross = subtotal * overhead_factor
    return {
        "status": "estimated_list_rate_reprice_before_approval",
        "credit_offset": 0.0,
        "profile": profile,
        "region": "us-central1",
        "minutes": minutes,
        "disk_gb": disk_gb,
        "egress_gib": egress_gib,
        "overhead_factor": overhead_factor,
        "vm_usd": round(vm_usd, 6),
        "disk_usd": round(disk_usd, 6),
        "egress_usd": round(egress_usd, 6),
        "subtotal_usd": round(subtotal, 6),
        "gross_estimate_usd": round(gross, 4),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    dev = commands.add_parser("dev")
    for field in ("profile", "zone", "name"):
        dev.add_argument(field)
    dev.add_argument("minutes", type=int)
    tmpl = commands.add_parser("template")
    tmpl.add_argument("profile")
    tmpl.add_argument("name")
    cost = commands.add_parser("cost")
    cost.add_argument("profile", choices=tuple(LIST_RATES_USD))
    cost.add_argument("minutes", type=int)
    cost.add_argument("--egress-gib", type=float, default=0.0)
    cost.add_argument("--overhead", type=float, default=1.35)
    resolve = commands.add_parser("artifact")
    resolve.add_argument("name")
    resolve.add_argument("--check-remote", action="store_true")
    args = parser.parse_args()
    if args.command == "dev":
        print(shlex.join(create(args.profile, args.zone, args.name, args.minutes)))
    elif args.command == "template":
        print(shlex.join(template(args.profile, args.name)))
    elif args.command == "cost":
        print(
            json.dumps(
                estimate_cost(
                    args.profile,
                    args.minutes,
                    egress_gib=args.egress_gib,
                    overhead_factor=args.overhead,
                ),
                indent=2,
            )
        )
    else:
        entry = artifact(args.name)
        if args.check_remote:
            check_remote(entry)
        print(json.dumps(entry, indent=2))
