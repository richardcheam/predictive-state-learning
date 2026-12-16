"""Operator side of a single approved G4 session. Never retry an ambiguous insert."""

import datetime as dt, json, subprocess as sp, sys, time, hashlib
from pathlib import Path
import os
import re
from bootstrap import generate

P = "predictive-state-learning"
RUN = os.environ.get("TACO_RUN", "psl-taco-vitasoy-01")
if not re.fullmatch(r"psl-taco-vitasoy-[0-9]{2}", RUN):
    raise ValueError("Invalid Taco attempt ID")
BASE = "gs://" + P + "-p1-artifacts/inputs/" + "psl-taco-vitasoy-01/"
HOST = "cos-125-19216-903-17"


def call(*args, check=True):
    return sp.run(
        ["gcloud", "compute", *args, "--project=" + P, "--format=json", "--quiet"],
        capture_output=True,
        check=check,
        timeout=100,
    )


def clean(folder):
    inventory = {}
    for kind in ["instances", "disks", "addresses", "snapshots"]:
        inventory[kind] = [
            r["name"]
            for r in json.loads(call(kind, "list").stdout)
            if r["name"] == RUN or r.get("labels", {}).get("psl-run") == RUN
        ]
    (folder / "inventory.json").write_text(json.dumps(inventory))
    if any(inventory.values()):
        raise RuntimeError("active resources")


def lifecycle(vm, deadline):
    s = vm["scheduling"]
    (n,) = vm["networkInterfaces"]
    (d,) = vm["disks"]
    (sa,) = vm["serviceAccounts"]
    meta = {i["key"]: i["value"] for i in vm["metadata"]["items"]}
    return (
        s["instanceTerminationAction"] == "DELETE"
        and s["provisioningModel"] == "SPOT"
        and not s["automaticRestart"]
        and s["onHostMaintenance"] == "TERMINATE"
        and dt.datetime.fromisoformat(
            s["terminationTime"].replace("Z", "+00:00")
        ).timestamp()
        == deadline
        and n["subnetwork"].endswith("/psl-p1-iowa")
        and not n.get("accessConfigs")
        and not n.get("ipv6AccessConfigs")
        and d["autoDelete"]
        and d["boot"]
        and int(d["diskSizeGb"]) == 200
        and sa["email"] == f"psl-worker@{P}.iam.gserviceaccount.com"
        and meta["enable-oslogin"] == "TRUE"
        and vm["machineType"].endswith("/g4-standard-48")
        and meta["psl-deadline"] == str(deadline)
    )


def launch(root):
    cfg = json.loads((root / "approved.json").read_text())
    if not 0 < cfg["gross"] <= 6 or not 0 <= time.time() - cfg["priced"] < 1800:
        raise ValueError("reprice")
    script = root / "startup.sh"
    script.write_text(generate(cfg["image"]))
    client = Path(__file__).resolve().parents[1] / "smolwam/object_storage.py"
    begin = time.time()
    (root / "search").mkdir()
    end = begin + 1800
    i = 0
    while time.time() + 120 < end:
        zone = "us-central1-" + "cbf"[i % 3]
        folder = root / "search" / str(i)
        folder.mkdir()
        clean(folder)
        call("machine-types", "describe", "g4-standard-48", "--zone=" + zone)
        deadline = int(time.time()) + 5340
        stamp = dt.datetime.fromtimestamp(deadline, dt.timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        )
        meta = {
            "enable-oslogin": "TRUE",
            "block-project-ssh-keys": "TRUE",
            "serial-port-enable": "FALSE",
            "psl-mode": "gpu",
            "psl-run": RUN,
            "psl-deadline": deadline,
        }
        for key in ["inputs", "bundle"]:
            meta["psl-" + key] = BASE + cfg[key]
            meta["psl-" + key + "-sha256"] = cfg[key + "_sha256"]
        sp.run(
            [
                "bash",
                script,
                "--validate-launch",
                RUN,
                str(deadline),
                meta["psl-bundle"],
                cfg["bundle_sha256"],
                meta["psl-inputs"],
                cfg["inputs_sha256"],
                "gpu",
            ],
            check=True,
        )
        args = [
            "instances",
            "create",
            RUN,
            "--zone=" + zone,
            "--machine-type=g4-standard-48",
            "--image=" + HOST,
            "--image-project=cos-cloud",
            "--provisioning-model=SPOT",
            "--network-interface=subnet=psl-p1-iowa,nic-type=GVNIC,no-address",
            "--boot-disk-size=200GB",
            "--boot-disk-type=hyperdisk-balanced",
            "--boot-disk-provisioned-iops=3000",
            "--boot-disk-provisioned-throughput=140",
            "--boot-disk-auto-delete",
            "--service-account=psl-worker@" + P + ".iam.gserviceaccount.com",
            "--scopes=cloud-platform",
            "--maintenance-policy=TERMINATE",
            "--no-restart-on-failure",
            "--termination-time=" + stamp,
            "--instance-termination-action=DELETE",
            "--labels=psl-run=" + RUN,
            "--metadata=" + ",".join(f"{k}={v}" for k, v in meta.items()),
            f"--metadata-from-file=startup-script={script},psl-storage-client={client}",
        ]
        (folder / "request.json").write_text(json.dumps(args))
        ans = call(*args, check=False)
        (folder / "response.json").write_bytes(ans.stdout)
        (folder / "stderr.log").write_bytes(ans.stderr)
        if ans.returncode == 0:
            (root / "allocated.json").write_text(json.dumps([zone, deadline]))
            vm = json.loads(call("instances", "describe", RUN, "--zone=" + zone).stdout)
            (folder / "vm.json").write_text(json.dumps(vm))
            if not lifecycle(vm, deadline):
                raise RuntimeError("verify lifecycle immediately")
            (root / "verified.json").write_text(json.dumps([zone, deadline]))
            print("verified", zone, stamp, flush=True)
            return
        clean(folder)
        if b"ZONE_RESOURCE_POOL_EXHAUSTED" not in ans.stderr:
            raise RuntimeError("inspect rejected request")
        print("capacity", zone, flush=True)
        i += 1
        time.sleep(min(120, 20 * i, max(0, end - time.time())))
    raise TimeoutError("capacity window")


if __name__ == "__main__":
    launch(Path(sys.argv[1]))
