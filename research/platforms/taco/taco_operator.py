"""Detached replacement operator, from pre-admission through verified teardown."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import launch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from supervise_gce import supervise


def main(root):
    gcloud = shutil.which("gcloud")
    if not gcloud:
        raise RuntimeError("gcloud missing in service environment")
    if int(launch.RUN.rsplit("-", 1)[-1]) < 2:
        raise RuntimeError("Provide a fresh Taco attempt ID")
    try:
        (root / "operator-started").mkdir()
    except FileExistsError as error:
        raise RuntimeError(
            "Attempt authorization already consumed by an operator"
        ) from error
    recovery = root / "recovered"
    recovery.mkdir(exist_ok=True)
    subprocess.run(
        [gcloud, "auth", "print-access-token"],
        stdout=subprocess.DEVNULL,
        check=True,
        timeout=30,
    )
    launch.clean(root)
    (root / "operator-ready").touch()
    try:
        launch.launch(root)
    except BaseException:
        # Insert transport failures can be ambiguous. Inspect the unique attempt ID
        # before returning and never submit another request on that path.
        inventory = json.loads(
            launch.call("instances", "list", "--filter=name=" + launch.RUN).stdout
        )
        for instance in inventory:
            if instance["name"] == launch.RUN:
                zone = instance["zone"].rsplit("/", 1)[-1]
                launch.call("instances", "delete", launch.RUN, "--zone=" + zone)
        launch.clean(root)
        raise
    zone, deadline = json.loads((root / "verified.json").read_text())
    prefix = f"{launch.BASE.split('/inputs/')[0]}/runs/{launch.RUN}"
    config = dict(
        gcloud=gcloud,
        project=launch.P,
        zone=zone,
        instance=launch.RUN,
        terminal_receipt=prefix + "/final.receipt.json",
        gates=[],
    )

    def recover(name, release=False):
        args = [
            sys.executable,
            str(Path(__file__).with_name("restore.py")),
            str(recovery),
            name,
        ]
        if release:
            args += ["--release", str(root / "goals.json")]
        return args

    config["recover_terminal"] = recover("final")
    config["bootstrap_log"] = prefix + "/bootstrap.log"
    config["bootstrap_destination"] = str(recovery / "bootstrap.log")
    for name, minute in (
        ("preflight", 40),
        ("firm", 58),
        ("gentle", 81),
        ("final", 85),
    ):
        config["gates"].append(
            dict(
                name=name,
                expires=deadline - (89 - minute) * 60,
                receipt=f"{prefix}/{name}.receipt.json",
                recover=recover(name, name in ("preflight", "firm")),
            )
        )
    (root / "operator-config.json").write_text(json.dumps(config, indent=2))
    try:
        supervise(config)
    finally:
        launch.clean(root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    main(parser.parse_args().root)
