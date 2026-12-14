"""Verify GCE's allocation-relative lifetime before releasing the guest bootstrap."""

import argparse
from datetime import datetime
import json
from pathlib import Path
import time


def epoch(timestamp):
    return datetime.fromisoformat(timestamp.replace("Z", "+00:00")).timestamp()


def provider_deadline(vm):
    reported = vm.get("resourceStatus", {}).get("scheduling", {}).get("terminationTimestamp")
    top_level = vm.get("terminationTimestamp")
    if reported and top_level and abs(epoch(reported) - epoch(top_level)) > 1:
        raise ValueError("Conflicting provider deletion timestamps")
    if not (reported or top_level):
        raise ValueError("Missing provider deletion timestamp")
    return reported or top_level


def verified_epoch(vm, *, run, zone, subnet, model, seconds, now, machine_type="g2-standard-4"):
    scheduling = vm["scheduling"]
    disk, = vm["disks"]
    nic, = vm["networkInterfaces"]
    identity, = vm["serviceAccounts"]
    metadata = {m["key"]: m["value"] for m in vm["metadata"]["items"]}
    if not (
        vm["status"] == "RUNNING" and vm["name"] == run and vm["zone"].endswith("/" + zone)
        and machine_type in ("g2-standard-4", "g2-standard-8", "g4-standard-6")
        and vm["machineType"].endswith("/" + machine_type)
        and scheduling["provisioningModel"] == model
        and scheduling["instanceTerminationAction"] == "DELETE"
        and scheduling["onHostMaintenance"] == "TERMINATE" and not scheduling["automaticRestart"]
        and not vm.get("deletionProtection") and int(scheduling["maxRunDuration"]["seconds"]) == seconds
        and disk["boot"] and disk["autoDelete"] and int(disk["diskSizeGb"]) == 100
        and nic["subnetwork"].endswith("/" + subnet) and nic["network"].endswith("/psl-p1-vpc")
        and not nic.get("accessConfigs") and not nic.get("ipv6AccessConfigs")
        and identity["email"] == "psl-worker@predictive-state-learning.iam.gserviceaccount.com"
        and metadata.get("enable-oslogin") == "TRUE" and metadata.get("block-project-ssh-keys") == "TRUE"
        and metadata.get("serial-port-enable") == "FALSE" and metadata.get("psl-mode") == "branching"
        and metadata.get("psl-lifecycle") == "allocation-relative" and metadata.get("psl-run") == run
        and metadata.get("psl-host-profile", "") == ("g4-fractional" if machine_type == "g4-standard-6" else "")
        and "psl-deadline" not in metadata
    ):
        raise ValueError("Provider lifecycle, private network or metadata verification failed")
    start = epoch(vm["lastStartTimestamp"])
    end = epoch(provider_deadline(vm))
    # GCE can start its runtime timer while exposing the instance as STAGING.
    # An earlier end shortens the budget. A later one would violate the ceiling.
    if not (seconds - 15 <= end - start <= seconds + 2 and start - 5 <= now <= start + 115):
        raise ValueError("Provider deadline is stale or disagrees with allocation-relative cap")
    return int(end)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("vm", type=Path)
    parser.add_argument("--run", required=True)
    parser.add_argument("--zone", required=True)
    parser.add_argument("--subnet", required=True)
    parser.add_argument("--model", default="FLEX_START", choices=("FLEX_START", "SPOT"))
    parser.add_argument("--seconds", type=int, default=2640, choices=(2280, 2640))
    args = parser.parse_args()
    print(verified_epoch(json.loads(args.vm.read_bytes()), run=args.run, zone=args.zone,
          subnet=args.subnet, model=args.model, seconds=args.seconds, now=time.time()))
