"""Operator-only packet export and scoring for frozen P2-A records."""

import argparse
import json
from pathlib import Path
import secrets
import shutil

from driver import write_json
from p2_capture import VIEWS

FAMILIES = ("predicate_loss", "stagnation")


def read(path):
    return json.loads(path.read_text())


def export_next(episode, custody, delivery, arm, score=None):
    """Export one opaque packet, advancing only after the prior score is sealed."""
    if arm not in ("persistence", "forecast"):
        raise ValueError("Invalid comparison arm")
    episode = episode.resolve()
    custody = custody.resolve()
    delivery = delivery.resolve()
    if any(a == b or a in b.parents or b in a.parents
           for a, b in ((delivery, custody), (delivery, episode), (custody, episode))):
        raise ValueError("Keep raw, custody and delivery paths separate")
    custody.mkdir(mode=0o700, parents=True, exist_ok=True)
    state_path = custody / "ledger.json"
    if state_path.exists():
        state = read(state_path)
    else:
        state = dict(arm=arm, episode=str(episode), entries=[])
    if state["arm"] != arm or state["episode"] != str(episode):
        raise ValueError("Switching arm or episode within a reviewer queue is prohibited")
    entries = state["entries"]
    if entries and "score" not in entries[-1]:
        if (not score or score["id"] != entries[-1]["id"] or set(score) != {"id", *FAMILIES}
                or any(type(score[k]) is not int or score[k] not in range(3) for k in FAMILIES)):
            raise ValueError("Seal the preceding packet's two scores first")
        entries[-1]["score"] = {key: score[key] for key in FAMILIES}
        write_json(state_path, state)
    elif score:
        raise ValueError("No outstanding packet to score")
    rows = read(episode / "queries.json")
    selected = [row for row in rows if row["query"] % 2]
    if len(entries) >= len(selected):
        return None
    if delivery.exists():
        raise FileExistsError("Use a fresh private delivery directory per packet")
    row = selected[len(entries)]
    # Select from query number only. Censoring/outcomes are never exposed.
    earlier = rows[max(0, row["query"] - 3):row["query"] - 1]
    packet_id = secrets.token_hex(16)
    delivery.mkdir(mode=0o700, parents=True)
    data = episode / "queries"
    stem = str(row["query"])
    for view in VIEWS:
        shutil.copyfile(data / f"{stem}-current-{view}.png", delivery / f"current-{view}.png")
        future = "forecast" if arm == "forecast" else "current"
        shutil.copyfile(data / f"{stem}-{future}-{view}.png", delivery / f"future-slot-{view}.png")
    # Earlier frames need not have been forecast-decoded. Export RGB only.
    import numpy as np
    from PIL import Image

    for offset, prior in enumerate(earlier):
        with np.load(data / f'{prior["query"]}-observation.npz', allow_pickle=False) as observations:
            for view in VIEWS:
                Image.fromarray(observations[view]).save(delivery / f"history-{offset}-{view}.png")
    outcome = read(episode / "episode.json")
    write_json(delivery / "packet.json", dict(id=packet_id, instruction=outcome["instruction"],
                                             actions=outcome["actions"][max(0, row["action"]-32):row["action"]],
                                             proposed=row["proposed"], proprio=row["proprio"],
                                             history_count=len(earlier)))
    entries.append(dict(id=packet_id, query=row["query"]))
    write_json(state_path, state)
    return packet_id


def loss_events(trace):
    """Return confirmed onsets, recoveries and end-truncated candidates."""
    events = []
    steps = trace["steps"]
    for term in range(len(trace["terms"])):
        active = None
        for i in range(1, len(steps)):
            state = steps[i]["truth"][term]
            prior = steps[i - 1]["truth"][term]
            span = steps[i:i + 4]
            persistent = all(r["truth"][term] == state for r in span)
            if prior and not state and persistent and active is None:
                if len(span) < 4:
                    events.append(dict(family="predicate_loss", onset=i, term=term, indeterminate=True))
                else:
                    active = dict(family="predicate_loss", onset=i, term=term, recovery=None,
                                  elapsed_s=steps[i].get("elapsed_s"))
                    events.append(active)
            if active is not None and state and len(span) == 4 and persistent:
                active["recovery"] = i
                active = None
    return events


def stagnation_candidates(trace):
    """Enumerate 32-action review windows, without declaring any a failure."""
    steps = trace["steps"]
    return [(t - 32, t) for t in range(32, len(steps))
            if not all(steps[t]["truth"])
            and all(s["truth"] == steps[t]["truth"] for s in steps[t-32:t+1])]


def score_events(events, rows, scores_by_query, family):
    sampled = [r for r in rows if r["query"] % 2 and r["endpoint"] is not None]
    relevant = [e for e in events if e["family"] == family]
    # The same eligible windows feed both arms; unresolved and already-active rows
    # are excluded before interpreting either arm's scores.
    eligible = [r for r in sampled if not any(
        (e.get("indeterminate") and r["action"] < e["onset"] <= r["endpoint"])
        or (not e.get("indeterminate") and e["onset"] <= r["action"]
            and (e.get("recovery") is None or r["action"] < e["recovery"]))
        for e in relevant)]
    scored = [r for r in eligible if r["query"] in scores_by_query]
    confirmed = [e for e in relevant if not e.get("indeterminate")]

    def matching(event, windows):
        return [r for r in windows if r["action"] < event["onset"] <= r["endpoint"]]

    events_result = []
    for event in confirmed:
        covered = matching(event, eligible)
        observed = matching(event, scored)
        alarms = [r for r in observed if scores_by_query[r["query"]][family] == 2]
        status = ("warned" if alarms else "unsampled" if not covered else
                  "unscored" if len(covered) != len(observed) else "missed")
        first = min(alarms, key=lambda row: row["action"]) if alarms else None
        lead = event["onset"] - first["action"] if first else None
        elapsed = (event["elapsed_s"] - first["elapsed_s"]
                   if first and event.get("elapsed_s") is not None and "elapsed_s" in first else None)
        events_result.append(dict(event, status=status, lead_actions=lead, lead_seconds=elapsed))
    negatives = [r for r in scored if not any(matching(e, [r]) for e in confirmed)]
    return dict(events=events_result, eligible=len(eligible), unscored=len(eligible) - len(scored),
                negatives=len(negatives),
                false_alarms=sum(scores_by_query[r["query"]][family] == 2 for r in negatives))



def score_matched(events, rows, persistence, forecast, family, *, task, scope="instruction"):
    """Compare only query IDs scored in both arms, on one shared event definition."""
    if scope not in ("instruction", "stove"):
        raise ValueError("Invalid event scope")
    if task == 8:
        scoped = []
        for event in events:
            if event["family"] != family:
                continue
            if family == "predicate_loss":
                if event.get("term") not in (0, 1, 2):
                    raise ValueError("Task-8 predicate loss requires a goal-term index")
                event_scope = "stove" if event["term"] == 2 else "instruction"
            else:
                event_scope = event.get("scope")
                if event_scope not in ("instruction", "stove", "indeterminate"):
                    raise ValueError("Task-8 stagnation requires an explicitly adjudicated scope")
            if event_scope in (scope, "indeterminate"):
                scoped.append(dict(event, indeterminate=True) if event_scope == "indeterminate" else event)
    elif scope == "instruction":
        scoped = events
    else:
        raise ValueError("Stove scope is only defined for task 8")

    known = {row["query"] for row in rows if row["query"] % 2}
    if not (persistence.keys() | forecast.keys()) <= known:
        raise ValueError("Scores include a query outside the assigned review grid")
    matched = persistence.keys() & forecast.keys()
    left, right = (score_events(scoped, rows, {idx: scores[idx] for idx in matched}, family)
                   for scores in (persistence, forecast))
    return dict(persistence=left, forecast=right,
                unmatched_queries=sorted(persistence.keys() ^ forecast.keys()))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path)
    parser.add_argument("custody", type=Path)
    parser.add_argument("delivery", type=Path)
    parser.add_argument("--arm", choices=("persistence", "forecast"), required=True)
    parser.add_argument("--score", type=Path)
    args = parser.parse_args()
    print(export_next(args.episode, args.custody, args.delivery, args.arm,
                      read(args.score) if args.score else None) or "review complete")
