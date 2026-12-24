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

    def recover_gate(gate):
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
            return True
        return False

    try:
        for gate in config["gates"]:
            while True:
                if now() >= gate["expires"]:
                    raise TimeoutError(gate["name"])
                if not exists("instances"):
                    raise RuntimeError("VM disappeared")
                if recover_gate(gate):
                    break
                if gate["name"] in ("preflight", "firm") and config.get(
                    "bootstrap_log"
                ):
                    bootstrap = command(
                        [
                            config["gcloud"],
                            "storage",
                            "objects",
                            "describe",
                            config["bootstrap_log"],
                            "--format=value(generation)",
                        ],
                        capture_output=True,
                        timeout=15,
                    )
                    if bootstrap.returncode == 0:
                        generation = bootstrap.stdout.decode().strip()
                        if not generation.isdecimal():
                            raise ValueError("Invalid bootstrap log generation")
                        command(
                            [
                                config["gcloud"],
                                "storage",
                                "cp",
                                config["bootstrap_log"] + "#" + generation,
                                config["bootstrap_destination"],
                            ],
                            check=True,
                            timeout=45,
                        )
                        raise RuntimeError("Bootstrap ended before " + gate["name"])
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
                        if recover_gate(gate):
                            break
                        command(config["recover_terminal"], check=True, timeout=60)
                        raise RuntimeError("Workload terminated before " + gate["name"])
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
