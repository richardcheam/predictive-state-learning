"""Integrity and capacity gates for the separately authorised P2 run."""

import json
import math
from pathlib import Path
import time

from driver import write_json
from session import (
    ArtifactBudgetExceeded, P2_ARTIFACT_BYTES, P2_RESERVE_BYTES, container_command,
    preserve_p2_essentials, run_case, run_container, time_budget,
)


def parity(original, observed):
    identity = ("suite", "task", "trial", "seed", "state_sha256", "selected_state_sha256",
                "success", "termination", "steps_including_settle", "model_calls")
    if any(original[key] != observed[key] for key in identity):
        raise ValueError("P2 anchor identity or terminal parity failed")
    a, b = original["actions"], observed["actions"]
    if len(a) != len(b):
        raise ValueError("P2 anchor action count diverged")
    for x, y in zip(a, b):
        if (len(x) != 7 or len(y) != 7 or x[-1] != y[-1]
                or any(not math.isfinite(i - j) or abs(i - j) > 1e-6 for i, j in zip(x, y))):
            raise ValueError("P2 anchor action parity failed")


def projection(captured, case_elapsed, publish_elapsed, bytes_per_case, remaining):
    if not 0 < captured <= 520:
        raise ValueError("Invalid anchor length")
    case_seconds = math.ceil(case_elapsed * max(1, 520 / captured) + publish_elapsed + 5)
    bytes_required = math.ceil(bytes_per_case * (1 + 24 * max(1, 520 / captured)))
    if 24 * case_seconds > min(remaining - 600, 2100) or bytes_required > P2_ARTIFACT_BYTES - P2_RESERVE_BYTES:
        raise TimeoutError("P2 worst-case time or artifact projection exceeds the envelope")
    return dict(case_seconds=case_seconds, bytes_required=bytes_required,
                captured_actions=captured, case_elapsed=case_elapsed, publish_elapsed=publish_elapsed)


def check(args, model, vae, assets, location, graphics_args, preserve):
    end = args.deadline - 2640
    name = "psl-p2-manifest"
    command = container_command(args.image, model, vae, assets, location, name, cos=True,
                                graphics_args=graphics_args)
    command[-1:-1] = ["--mount", f"type=bind,src={Path(__file__).parent},dst=/psl,readonly"]
    run_container([*command, "python", "/psl/driver.py", "--p2-manifest", "--model", model,
                   "--suite", "libero_10", "--task", "3", "--out", "/out"],
                  name, location / "manifest.log", time_budget(end, 90))
    common = dict(image=args.image, vae=vae, assets=assets, cos=True, graphics_args=graphics_args)
    original = location / "anchor-original"
    instrumented = location.parent / "anchor-instrumented"
    original.mkdir()
    instrumented.mkdir()
    run_case(model, ("libero_10", 3), original, time_budget(end, 120), False, p2_control=True, **common)
    started = time.monotonic()
    run_case(model, ("libero_10", 3, 0), instrumented, time_budget(end, 180), False, p2=True, **common)
    elapsed = time.monotonic() - started
    a, b = (json.loads((p / "episode.json").read_text()) for p in (original, instrumented))
    manifest = json.loads((location / "p2-manifest.json").read_text())
    if a["selected_state_sha256"] != manifest["anchor_state_sha256"]:
        raise ValueError("Anchor state differs from preflight manifest")
    parity(a, b)
    scratch = location.parent / "p2-anchor-staging"
    scratch.mkdir()
    started = time.monotonic()
    try:
        receipt = preserve(instrumented, args.target, scratch, "p2-anchor", min(end, time.time() + 120))
    except ArtifactBudgetExceeded:
        report = {"parity": "passed", "artifact_status": "budget_exceeded"}
        try:
            def publish(path, name, deadline):
                return preserve(path, args.target, scratch, name, deadline)

            report["essential_receipt"] = preserve_p2_essentials(
                instrumented, scratch, "p2-anchor", publish, min(args.deadline - 120, time.time() + 90))
        except (RuntimeError, OSError) as error:
            report["diagnostic_recovery_error"] = str(error)
        write_json(location / "p2-preflight.json", report)
        raise
    result = projection(len(b["actions"]), elapsed, time.monotonic() - started,
                        receipt["bytes"], args.deadline - time.time())
    write_json(location / "p2-preflight.json", dict(**result, parity="passed", receipt=receipt, deadline=args.deadline))
    return result
