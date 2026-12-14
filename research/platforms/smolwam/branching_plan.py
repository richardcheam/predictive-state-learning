"""Frozen manifest and dependency-free branching summary."""

import hashlib
import json
from pathlib import Path


MANIFEST_SHA256 = "d09e9286f35d5d41c3c1a99134e95f9f420c3c28f2c9a0c5c1ca8c5fc53ecece"
BRANCHES = ("native", "attenuated", "replan")


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def manifest():
    raw = Path(__file__).with_name("branching_manifest.json").read_bytes()
    if sha(raw) != MANIFEST_SHA256:
        raise ValueError("Frozen branching manifest hash mismatch")
    return json.loads(raw)


def summarize(rows, gate):
    eligible = [r for r in rows if r["status"] == "completed"]
    contrasts = {}
    for branch in BRANCHES[1:]:
        native = [int(r["branches"]["native"]["success"]) for r in eligible]
        other = [int(r["branches"][branch]["success"]) for r in eligible]
        wins = sum(a > b for a, b in zip(native, other))
        losses = sum(a < b for a, b in zip(native, other))
        n = len(eligible)
        contrasts[branch] = dict(native_wins=wins, alternative_wins=losses,
            ties=n - wins - losses,
            oracle_over_uniform=(wins + losses) / (2 * n) if n else None,
            oracle_over_best_fixed=min(wins, losses) / n if n else None)
    comparison = contrasts["attenuated"]
    per_task = {task: sum(r["task"] == task for r in eligible) for task in (3, 4)}
    coverage = all(n >= gate["min_eligible_per_task"] for n in per_task.values())
    passes = (coverage and comparison["native_wins"] + comparison["alternative_wins"]
              >= gate["min_discordant_starts"]
              and comparison["oracle_over_best_fixed"] >= gate["min_oracle_advantage"])
    ineligible = [{k: row[k] for k in ("task", "trial", "status")} for row in rows
                  if row["status"] in ("terminal_before_anchor", "anchor_unreached")]
    return dict(eligible_per_task=per_task, ineligible_starts=ineligible, contrasts=contrasts,
                coverage_pass=coverage, headroom_pass=passes, cases=rows)
