"""Generate local, content-addressed BigQuery batches from a recovered P1 run."""

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
from statistics import mean


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def fingerprint(value):
    return hashlib.sha256(encode(value)).hexdigest()


def read(path):
    return json.loads(path.read_text())


def prepare(root, output):
    evidence = root / "evidence"
    final = root / "episodes/final"
    manifest = read(final / "run.json")
    provenance = read(evidence / "execution-provenance.json")
    vm = read(evidence / "vm-verified.json")
    results = read(evidence / "p1-results.json")
    run_id = manifest["run_id"]
    cases = read(final / "cases.json")
    assert run_id == vm["name"] and len(cases) == 12
    delete, = (op for op in read(evidence / "compute-operations.json") if op["operationType"] == "delete")
    assert delete["status"] == "DONE" and not delete.get("error")
    run = dict(run_id=run_id, attempt_id=run_id, protocol=manifest["protocol"],
               model_revision=manifest["model_revision"], staging_git_commit=manifest["git_commit"],
               execution_git_commit=provenance["execution_git_commit"],
               supervisor_sha256=provenance["supervisor_sha256"],
               container_digest=manifest["container"].split("@")[1], seed=manifest["seed"],
               provider=manifest["provider"], zone=vm["zone"].rsplit("/", 1)[-1],
               start_time=datetime.fromisoformat(vm["creationTimestamp"]).isoformat(),
               end_time=datetime.fromisoformat(delete["endTime"]).isoformat(), status="completed",
               estimated_vm_disk_usd=results["gross_vm_disk_usd_estimate"], actual_billed_usd=None)
    episodes = []
    for case in cases:
        suite, task, trial = (case[k] for k in ("suite", "task", "trial"))
        location = root / "episodes" / f"{suite}-{task}-{trial}"
        x = read(location / "episode.json") if (location / "episode.json").is_file() else {}
        if case["status"] == "completed":
            assert (x["suite"], x["task"], x["trial"], x["seed"]) == (suite, task, trial, run["seed"])
            assert len(x["latencies_s"]) == x["model_calls"]
        slot = dict(suite=suite, task=task, trial=trial)
        condition = (fingerprint(dict(**slot, seed=run["seed"], split=manifest["split"],
                                      state_sha256=x["state_sha256"])) if x else None)
        episodes.append(dict(run_id=run_id, attempt_id=run_id, episode_id=fingerprint(slot),
                             **slot, condition_id=condition, split=manifest["split"],
                             status=case["status"], success=x.get("success"), termination=x.get("termination"),
                             duration_s=x.get("duration_s"), executed_actions=len(x["actions"]) if x else None,
                             model_calls=x.get("model_calls"),
                             mean_inference_ms=1000 * mean(x["latencies_s"]) if x.get("latencies_s") else None))
    assert len({x["episode_id"] for x in episodes}) == len(cases)
    assert sum(x["success"] is True for x in episodes) == results["successes"]
    output.mkdir(parents=True, exist_ok=True)
    metadata = {}
    for table, rows in (("runs", [run]), ("episodes", episodes)):
        data = b"".join(encode(dict(**row, row_sha256=fingerprint(row))) + b"\n" for row in rows)
        (output / f"{table}.jsonl").write_bytes(data)
        metadata[table] = dict(rows=len(rows), size=len(data), sha256=hashlib.sha256(data).hexdigest())
    (output / "batch.json").write_bytes(encode(dict(schema_version=1, batch_id=fingerprint(metadata),
                                                   tables=metadata)) + b"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.archive, args.output)
