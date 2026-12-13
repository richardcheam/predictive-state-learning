"""Reject broken image dependencies except LIBERO's audited unused extras."""

import subprocess
import sys


check = subprocess.run([sys.executable, "-m", "pip", "check"], text=True, capture_output=True)
print(check.stdout, end="")
print(check.stderr, end="", file=sys.stderr)
if check.returncode:
    missing_extras = {
        f"libero 0.1.1 requires {package}, which is not installed."
        for package in ("hf-egl-probe", "hydra-core", "robomimic", "thop", "wandb")
    }
    findings = set(check.stdout.lower().splitlines())
    if not findings or not findings <= missing_extras:
        raise SystemExit(check.returncode)
