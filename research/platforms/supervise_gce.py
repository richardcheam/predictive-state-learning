"""Persistent operator monitor. Run under a service manager outside the interactive shell."""

import argparse
import json
from pathlib import Path
import subprocess
import time


def supervise(config, command=subprocess.run, now=time.time, sleep=time.sleep):
    def compute(*args):
        return command(
            [
                config["gcloud"],
                "compute",
                *args,
                "--project",
                config["project"],
                "--quiet",
                "--format=json",
            ],
            timeout=45,
            capture_output=True,
            check=True,
        )

    def exists(kind):
        result = compute(kind, "list", "--filter", "name=" + config["instance"])
        return any(
            item["name"] == config["instance"] for item in json.loads(result.stdout)
        )

    try:
        for gate in config["gates"]:
            while True:
                if now() >= gate["expires"]:
                    raise TimeoutError(gate["name"])
                if not exists("instances"):
                    raise RuntimeError("VM disappeared")
                if gate["name"] != "final" and config.get("terminal_receipt"):
                    terminal = command(
                        [
                            config["gcloud"],
                            "storage",
                            "objects",
                            "describe",
                            config["terminal_receipt"],
                        ],
                        capture_output=True,
                        timeout=15,
                    )
                    if terminal.returncode == 0:
                        command(config["recover_terminal"], check=True, timeout=60)
                        raise RuntimeError("Workload terminated before " + gate["name"])
                receipt = command(
                    [
                        config["gcloud"],
                        "storage",
                        "objects",
                        "describe",
                        gate["receipt"],
                    ],
                    capture_output=True,
                    timeout=15,
                )
                if receipt.returncode == 0:
                    command(
                        gate["recover"],
                        check=True,
                        timeout=min(120, max(1, gate["expires"] - now())),
                    )
                    break
                sleep(5)
    finally:
        if exists("instances"):
            compute("instances", "delete", config["instance"], "--zone", config["zone"])
        if exists("instances") or exists("disks"):
            raise RuntimeError("Cleanup incomplete")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    supervise(json.loads(parser.parse_args().config.read_text()))
