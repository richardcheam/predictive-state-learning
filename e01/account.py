"""Resource ledger: run a command and append wall time, CPU time (user + system, whole child tree) and peak memory.

Usage: python -m e01.account --ledger research/experiments/E01/m1/ledger.jsonl --label tests --category verification -- <command>
Categories: production (the cold M1 run), verification (tests, reproduction), dev (development runs), e0 (encoder diagnostics).
Wall time and CPU time are recorded separately; CPU time is the user + system time of the child process tree.
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import subprocess
import sys
import time


def _git(*a):
    return subprocess.run(["git", *a], capture_output=True, text=True).stdout.strip()


def run(ledger, label, category, cmd, output=None, exclude=("research/experiments/E01/m1", "research/experiments/E01/m2")):
    r0, t0 = resource.getrusage(resource.RUSAGE_CHILDREN), time.time()
    dirty = _git("status", "--porcelain", "--", ".", *[f":!{e}" for e in exclude])
    if output:  # capture the child's own stdout/stderr (no shell pipeline, so the recorded status is the command's own)
        os.makedirs(os.path.dirname(output) or ".", exist_ok=True)
        with open(output, "w") as fo:
            code = subprocess.run(cmd, stdout=fo, stderr=subprocess.STDOUT).returncode
        sys.stdout.write(open(output).read()[-2000:])
    else:
        code = subprocess.run(cmd).returncode
    r1, wall = resource.getrusage(resource.RUSAGE_CHILDREN), time.time() - t0
    rec = dict(label=label, category=category, command=" ".join(cmd), exit_code=code, wall_seconds=round(wall, 1),
               user_cpu_seconds=round(r1.ru_utime - r0.ru_utime, 1), system_cpu_seconds=round(r1.ru_stime - r0.ru_stime, 1),
               peak_rss_mb_children_max=round(r1.ru_maxrss / 2 ** 20, 1), commit=_git("rev-parse", "HEAD"), output_file=output,
               tree_clean=dirty == "", cpu_count=os.cpu_count(), timestamp=time.strftime("%Y-%m-%dT%H:%M:%S"))
    os.makedirs(os.path.dirname(ledger) or ".", exist_ok=True)
    with open(ledger, "a") as f:
        f.write(json.dumps(rec) + "\n")
    return code


def totals(ledger_path, prior_path=None):
    """Sum CPU and wall time over the ledger (and over the documented unmeasured prior development estimate)."""
    rows = [json.loads(x) for x in open(ledger_path)] if os.path.exists(ledger_path) else []
    cpu = sum(r["user_cpu_seconds"] + r["system_cpu_seconds"] for r in rows)
    wall = sum(r["wall_seconds"] for r in rows)
    by = {}
    for r in rows:
        d = by.setdefault(r["category"], dict(n=0, wall_seconds=0.0, cpu_seconds=0.0, failed=0))
        d["n"] += 1
        d["wall_seconds"] += r["wall_seconds"]
        d["cpu_seconds"] += r["user_cpu_seconds"] + r["system_cpu_seconds"]
        d["failed"] += int(r["exit_code"] != 0)
    prior = json.load(open(prior_path)) if prior_path and os.path.exists(prior_path) else None
    return dict(entries=len(rows), wall_seconds=wall, cpu_seconds=cpu, by_category=by, rows=rows,
                prior_estimate_cpu_seconds=None if prior is None else prior["upper_bound_cpu_seconds"], prior=prior)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ledger", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--category", required=True, choices=["production", "verification", "dev", "e0"])
    ap.add_argument("--output", default=None, help="write the command's stdout+stderr here; the exit code recorded is the command's own")
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd
    sys.exit(run(a.ledger, a.label, a.category, cmd, a.output))


if __name__ == "__main__":
    main()
