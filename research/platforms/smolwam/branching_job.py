"""Bound the frozen branching experiment on the existing headless supervisor."""

import hashlib
import json
from pathlib import Path
import subprocess
import time
import uuid

from branching_plan import MANIFEST_SHA256, manifest, summarize
from driver import write_json
from session import ArtifactBudgetExceeded, container_command, run_case, run_container, stage, time_budget


# Includes graphics/bootstrap evidence and receipts outside the scientific bundle pool.
ANCILLARY_BYTES = 64 * 1024**2
DIAGNOSTIC_BYTES = 8 * 1024**2
FINAL_BYTES = 1024**2
L4_ANCHOR_SHA256 = "a1c937876bb1f5d56fa6b2ffa09ba79401001d8321f7ad7d8f7bcf593c346908"
G4_PARITY_ACTIONS = 530


def worker_command(args, model, vae, assets, location, graphics_args, *options):
    name = f"psl-branch-{uuid.uuid4().hex}"
    command = container_command(args.image, model, vae, assets, location, name, cos=True,
                                graphics_args=graphics_args)
    source = Path(__file__).parent
    command[-1:-1] = ["--mount", f"type=bind,src={source},dst=/psl,readonly"]
    return name, [*command, "python", "/psl/branching.py", "--out", "/out", *options]


def publish_essential(location, scratch, name, publish, deadline):
    essential = scratch / f"{name}-essential"
    essential.mkdir()
    for filename in ("status.json", "trial.json", "actions.jsonl", "trace.jsonl", "evaluation.log"):
        source = location / filename
        if source.is_file() and source.stat().st_size <= 1024**2:
            (essential / filename).write_bytes(source.read_bytes())
    return publish(essential, essential.name, deadline, special=DIAGNOSTIC_BYTES)


def execute_branching(args, model, vae, assets, preflight, release_gate):
    from graphics import diagnose
    from recovery_gate import challenge

    plan = manifest()
    limits = plan["limits"]
    now = time.time()
    if (args.image != plan["image"] or not 0 < args.deadline - now <= limits["delete_after_seconds"]
            or not args.run_id.startswith("psl-branch-")):
        raise ValueError("Unexpected branching image, run identifier or provider deadline")
    reference_path = getattr(args, "branching_g4_reference", None)
    reference = None
    if reference_path:
        raw = reference_path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != L4_ANCHOR_SHA256:
            raise ValueError("Archived L4 engineering anchor hash mismatch")
        reference = json.loads(raw)
    reference_actions = G4_PARITY_ACTIONS if reference_path else 0
    if reference_path and not (
        reference["suite"] == "libero_10" and reference["task"] == 3 and reference["trial"] == 0
        and reference["seed"] == plan["seed"] and reference["steps_including_settle"] == reference_actions
        and len(reference["actions"]) == reference_actions - plan["settle"]
    ):
        raise ValueError("Unexpected archived L4 engineering anchor")
    if len(plan["cases"]) * 3 * (plan["settle"] + plan["anchor_cap"] + plan["horizon"]) + (
            plan["settle"] + plan["anchor_cap"] + plan["horizon"]
            + limits["egl_step_reserve"] + limits["model_preflight_steps"] + reference_actions) > limits["actions"]:
        raise ValueError("Frozen worst-case action allowance exceeds cap")
    end = args.deadline - limits["delete_after_seconds"] + limits["collection_seconds"]
    args.out.mkdir()
    metadata = args.out / "metadata"
    metadata.mkdir()
    scratch = args.out / "staging"
    scratch.mkdir()
    write_json(metadata / "execution.json", dict(run_id=args.run_id, launch=json.loads(args.manifest.read_text()),
               manifest_sha256=MANIFEST_SHA256, provider_deadline=args.deadline, collection_end=end))
    cases = [dict(**case, status="unattempted") for case in plan["cases"]]
    write_json(metadata / "cases.json", cases)
    receipts = []
    remaining = limits["artifact_bytes"] - ANCILLARY_BYTES - DIAGNOSTIC_BYTES - FINAL_BYTES

    def publish(path, name, deadline, *, special=None):
        nonlocal remaining
        receipt = stage(path, args.target, scratch, name, deadline,
                        max_bytes=remaining if special is None else special)
        if special is None:
            remaining -= receipt["bytes"]
        receipts.append(receipt)
        return receipt

    # Charge all possible pinned EGL and model-preflight settling, even on failure.
    charged = limits["egl_step_reserve"] + limits["model_preflight_steps"] + reference_actions
    integrity_done = False
    try:
        publish(metadata, "planned", min(end, time.time() + 120))
        graphics_args = diagnose(args.image, model, vae, assets, args.out.parent, args.target,
                                 args.deadline, reserve=1500, max_bytes=16 * 1024**2,
                                 device="RTX PRO 6000" if reference_path else "L4")
        location = args.out / "preflight"
        location.mkdir()
        preflight(location, time_budget(end, 180), graphics_args)
        name, command = worker_command(args, model, vae, assets, location, graphics_args, "--verify-only")
        run_container(command, name, location / "pins.log", time_budget(end, 90))
        proof = json.loads((location / "branching-pins.json").read_text())
        if proof != dict(manifest_sha256=MANIFEST_SHA256, cases=plan["cases"]):
            raise ValueError("Unexpected frozen branching preflight")
        if reference_path:
            from p2_preflight import parity

            anchor = args.out / "g4-engineering-anchor"
            anchor.mkdir()
            try:
                run_case(model, ("libero_10", 3), anchor, time_budget(end, 120), False,
                         image=args.image, vae=vae, assets=assets, cos=True, graphics_args=graphics_args,
                         p2_control=True)
                observed = json.loads((anchor / "episode.json").read_text())
                parity(reference, observed)
                write_json(location / "g4-parity.json", dict(status="passed", actions=reference_actions,
                           atol=1e-6, device="RTX PRO 6000",
                           reference_sha256=L4_ANCHOR_SHA256))
            finally:
                publish(anchor, anchor.name, min(end, time.time() + 120))
        challenge(location / "challenge.json", args.run_id, min(end - 600, time.time() + 300))
        receipt = publish(location, "preflight", min(end - 600, time.time() + 120))
        release_gate(location, receipt)

        quantum = plan["settle"] + plan["anchor_cap"] + plan["horizon"]
        per_case_seconds = 60
        for index, case in enumerate(cases):
            if time.time() + per_case_seconds * (len(cases) - index) > end:
                raise TimeoutError("Insufficient time to attempt the remaining frozen cases")
            maximum = quantum * (3 + int(not integrity_done))
            if charged + maximum > limits["actions"]:
                raise RuntimeError("Insufficient remaining action allowance")
            tag = f"libero_10-{case['task']}-{case['trial']}"
            location = args.out / tag
            location.mkdir()
            write_json(location / "status.json", dict(**case, phase="starting", action_reserve=maximum))
            publish(location, tag + "-started", min(end, time.time() + 60))
            started = time.monotonic()
            case["status"] = "interrupted"
            try:
                options = ["--task", str(case["task"]), "--trial", str(case["trial"]),
                           "--deadline", str(end)]
                if not integrity_done:
                    options.append("--integrity")
                name, command = worker_command(args, model, vae, assets, location, graphics_args, *options)
                run_container(command, name, location / "evaluation.log", time_budget(end, 180))
                result = json.loads((location / "trial.json").read_text())
                expected_state = plan["tasks"][str(case["task"])]["selected"][str(case["trial"])]
                if (result["state_sha256"] != expected_state
                        or any(result[k] != case[k] for k in ("task", "trial"))
                        or result["status"] not in ("completed", "terminal_before_anchor", "anchor_unreached")
                        or not 0 < result["actions_attempted"] <= maximum):
                    raise ValueError("Incomplete or unexpected branching result")
                with (location / "actions.jsonl").open() as stream:
                    if sum(1 for _ in stream) != result["actions_attempted"]:
                        raise ValueError("Case action journal and total disagree")
                if result["status"] == "completed" and not integrity_done:
                    if result["integrity"] != "passed":
                        raise ValueError("First eligible case did not pass contact replay")
                    integrity_done = True
                charged += result["actions_attempted"]
                case.update(result)
            except Exception as error:
                # A killed container may not flush a final result. Reserve its full bound.
                charged += maximum
                if not isinstance(error, (TimeoutError, subprocess.TimeoutExpired)):
                    case["status"] = "error"
                raise
            finally:
                write_json(location / "status.json", case)
                try:
                    publish(location, tag, min(args.deadline - 240, time.time() + 120))
                except ArtifactBudgetExceeded:
                    case["artifact_status"] = "partial"
                    publish_essential(location, scratch, tag, publish,
                                      min(args.deadline - 180, time.time() + 60))
                    raise
                except Exception:
                    case["artifact_status"] = "publication_failed"
                    raise
                case["artifact_status"] = "verified"
            write_json(metadata / "cases.json", cases)
            per_case_seconds = max(per_case_seconds, int(time.monotonic() - started) + 10)
    finally:
        summary = summarize(cases, plan["gate"])
        if any(c.get("artifact_status") != "verified" for c in cases):
            summary.update(coverage_pass=False, headroom_pass=False)
        write_json(metadata / "summary.json", dict(**summary,
                   action_upper_charge=charged, integrity_pass=integrity_done, receipts=receipts,
                   manifest_sha256=MANIFEST_SHA256))
        publish(metadata, "final", min(args.deadline - 120, time.time() + 90), special=FINAL_BYTES)
