"""Zero-GPU offline post-processing falsification pre-gate on recovered -04 OneStreamer-4B logs."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import numpy as np

from .metrics_and_traces import _horizon_bin, _micro_metrics, evaluate_sample_exact, parse_streaming_output_local

MONOTONIC_COUNT_TASKS = ("cumulative_counting", "dedup_counting")
SEMANTIC_TASKS = (
    "instant_event_alert",
    "semantic_condition_alert",
    "realtime_state_monitor",
    "explicit_target_grounding",
)

_STOPWORDS = {
    "about", "after", "again", "alert", "also", "been", "before", "being", "between",
    "both", "camera", "changes", "change", "count", "different", "during", "each",
    "every", "frame", "from", "have", "here", "into", "just", "keep", "know", "located",
    "make", "many", "monitor", "more", "most", "much", "only", "other", "over",
    "position", "running", "same", "scene", "screen", "seen", "show", "shown", "shows",
    "some", "starts", "still", "such", "tell", "than", "that", "their", "them", "then",
    "there", "these", "they", "this", "those", "through", "time", "times", "total",
    "under", "until", "very", "video", "what", "when", "whenever", "where", "which",
    "while", "with", "would", "your",
}

TRIAGED_CASES = [
    ("cumulative_counting::IquGEf1w-Us::119", 48.0, "false_alarm_burst"),
    ("dedup_counting::0kpiM7TWDZY::6", 1.0, "false_alarm_burst"),
    ("semantic_condition_alert::MnnT5w7Uey8::293", 130.0, "read_or_revision_failure"),
    ("explicit_target_grounding::PnU1PlgQaUY::75", 180.0, "read_or_revision_failure"),
    ("cumulative_counting::mKuvkN87Whk::187", 188.0, "horizon_content_decay"),
    ("dedup_counting::40by4TniPds::37", 198.0, "horizon_content_decay"),
]


def _extract_keywords(text: str) -> set[str]:
    toks = re.findall(r"[a-zA-Z]{4,}", (text or "").lower())
    return {t for t in toks if t not in _STOPWORDS}


def filter_f1_cooldown(emits: list[dict[str, Any]], cooldown_sec: float) -> list[dict[str, Any]]:
    """Strictly causal refractory cooldown: keep emit iff t - t_last_kept >= cooldown_sec."""
    kept: list[dict[str, Any]] = []
    last_t: float | None = None
    for e in sorted(emits, key=lambda x: float(x["t_sec"])):
        t = float(e["t_sec"])
        if last_t is None or (t - last_t) >= cooldown_sec:
            kept.append(e)
            last_t = t
    return kept


def filter_f2_monotonic_count(emits: list[dict[str, Any]], task: str) -> list[dict[str, Any]]:
    """Strictly causal dedup + monotonic increasing integer filter on cumulative/dedup counting."""
    if task not in MONOTONIC_COUNT_TASKS:
        return list(emits)
    kept: list[dict[str, Any]] = []
    last_count: int | None = None
    for e in sorted(emits, key=lambda x: float(x["t_sec"])):
        parsed = e.get("parsed")
        if not parsed or "count" not in parsed:
            parsed = parse_streaming_output_local(e.get("raw", ""), task)
        c = parsed.get("count")
        if c is None:
            continue
        c_int = int(c)
        if c_int <= 0:
            continue
        if last_count is None or c_int > last_count:
            kept.append(e)
            last_count = c_int
    return kept


def filter_f3_phcm_keyword_support(
    emits: list[dict[str, Any]],
    task: str,
    question: str,
    phcm_events: list[dict[str, Any]],
    semantic_only: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Strictly causal PHCM keyword-support abstention using only PHCM events with end <= t_emit + 1s."""
    if semantic_only and task not in SEMANTIC_TASKS:
        return list(emits), {"kept": len(emits), "abstained": 0, "no_phcm_yet": 0}
    q_kws = _extract_keywords(question)
    kept: list[dict[str, Any]] = []
    abstained = 0
    no_phcm_yet = 0
    for e in sorted(emits, key=lambda x: float(x["t_sec"])):
        t = float(e["t_sec"])
        causal_txt = " ".join(
            str(p.get("text", "")) for p in phcm_events if float(p.get("end", 0.0)) <= t + 1.0
        ).lower()
        if not causal_txt.strip():
            no_phcm_yet += 1
            abstained += 1
            continue
        e_kws = _extract_keywords(str(e.get("raw", "")))
        target_kws = e_kws | q_kws if (task in SEMANTIC_TASKS and e_kws) else q_kws
        if any(kw in causal_txt for kw in target_kws):
            kept.append(e)
        else:
            abstained += 1
    return kept, {"kept": len(kept), "abstained": abstained, "no_phcm_yet": no_phcm_yet}


def _apply_policy(
    pred: dict[str, Any],
    phcm_events: list[dict[str, Any]],
    policy: str,
) -> tuple[dict[str, Any], dict[str, int]]:
    task = pred["task"]
    emits = list(pred.get("predictions", []))
    stats = {"kept": len(emits), "abstained": 0, "no_phcm_yet": 0}

    if policy == "raw":
        out_emits = emits
    elif policy.startswith("F1_cd"):
        cd = float(policy.split("F1_cd")[1].rstrip("s"))
        out_emits = filter_f1_cooldown(emits, cd)
    elif policy == "F2_monotonic":
        out_emits = filter_f2_monotonic_count(emits, task)
    elif policy.startswith("F1F2_cd"):
        cd = float(policy.split("F1F2_cd")[1].rstrip("s"))
        out_emits = filter_f1_cooldown(filter_f2_monotonic_count(emits, task), cd)
    elif policy == "F3_phcm_all":
        out_emits, stats = filter_f3_phcm_keyword_support(
            emits, task, pred.get("question", ""), phcm_events, semantic_only=False
        )
    elif policy == "F3_phcm_semantic":
        out_emits, stats = filter_f3_phcm_keyword_support(
            emits, task, pred.get("question", ""), phcm_events, semantic_only=True
        )
    else:
        raise ValueError(f"Unknown policy: {policy}")

    mod = dict(pred)
    mod["predictions"] = out_emits
    return mod, stats


def _paired_video_bootstrap(
    rows_cand: list[dict[str, Any]],
    rows_raw: list[dict[str, Any]],
    n_boot: int = 2000,
    seed: int = 0,
) -> dict[str, Any]:
    """Video-cluster paired bootstrap CIs for TimeP, TimeR, TimeF1, ContAcc, JointF1 and deltas vs raw."""
    cand_m = _micro_metrics(rows_cand)
    raw_m = _micro_metrics(rows_raw)
    n = len(rows_cand)
    assert n == len(rows_raw)
    rng = np.random.default_rng(seed)

    keys = ("time_precision", "time_recall", "time_f1", "content_accuracy", "joint_f1")
    boots = {k: [] for k in keys}
    deltas = {k: [] for k in keys}

    for _ in range(n_boot):
        idxs = rng.integers(0, n, size=n)
        mc = _micro_metrics([rows_cand[i] for i in idxs])
        mr = _micro_metrics([rows_raw[i] for i in idxs])
        for k in keys:
            boots[k].append(mc[k])
            deltas[k].append(mc[k] - mr[k])

    out: dict[str, Any] = {
        "n_samples": cand_m["n_samples"],
        "num_gt": cand_m["num_gt"],
        "num_emits": cand_m["num_emits"],
        "tp_time": cand_m["tp_time"],
        "tp_content": cand_m["tp_content"],
        "fp": cand_m["fp"],
        "fn": cand_m["fn"],
    }
    for k in keys:
        out[k] = round(cand_m[k], 4)
        out[f"{k}_ci"] = [
            round(float(np.percentile(boots[k], 2.5)), 4),
            round(float(np.percentile(boots[k], 97.5)), 4),
        ]
        out[f"delta_{k}"] = round(cand_m[k] - raw_m[k], 4)
        out[f"delta_{k}_ci"] = [
            round(float(np.percentile(deltas[k], 2.5)), 4),
            round(float(np.percentile(deltas[k], 97.5)), 4),
        ]
    return out


def _horizon_180_metrics(
    evaluated: list[dict[str, Any]],
    preds_by_id: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Compute 180s+ horizon TimeR, TimeF1, ContentAcc, JointF1 (matching metrics_and_traces.py)."""
    tp_t = tp_c = fp = fn = 0
    for ev in evaluated:
        sid = ev["id"]
        emits = preds_by_id[sid].get("predictions", [])
        gts = preds_by_id[sid].get("ground_truth", [])
        for pm in ev["per_match"]:
            if _horizon_bin(float(gts[pm["gt_idx"]].get("trigger_time_sec", 0.0))) == "180s+":
                tp_t += 1
                if pm["content_ok"]:
                    tp_c += 1
        for ui in ev["unmatched_emit_indices"]:
            if _horizon_bin(float(emits[ui]["t_sec"])) == "180s+":
                fp += 1
        for gi in ev["unmatched_gt_indices"]:
            if _horizon_bin(float(gts[gi].get("trigger_time_sec", 0.0))) == "180s+":
                fn += 1
    tp = tp_t / (tp_t + fp) if (tp_t + fp) else 0.0
    tr = tp_t / (tp_t + fn) if (tp_t + fn) else 0.0
    tf1 = 2 * tp * tr / (tp + tr) if (tp + tr) else 0.0
    cacc = tp_c / tp_t if tp_t else 0.0
    jp = tp_c / (tp_t + fp) if (tp_t + fp) else 0.0
    jr = tp_c / (tp_t + fn) if (tp_t + fn) else 0.0
    jf1 = 2 * jp * jr / (jp + jr) if (jp + jr) else 0.0
    return {
        "num_gt": tp_t + fn,
        "num_emits": tp_t + fp,
        "tp_time": tp_t,
        "tp_content": tp_c,
        "time_recall": round(tr, 4),
        "time_f1": round(tf1, 4),
        "content_accuracy": round(cacc, 4),
        "joint_f1": round(jf1, 4),
    }


def run_offline_pregate(
    results_path: Path,
    phcm_path: Path,
    slice_path: Path,
    out_json: Path,
    n_boot: int = 2000,
) -> dict[str, Any]:
    raw_results = json.loads(results_path.read_text(encoding="utf-8"))
    phcm_traces = json.loads(phcm_path.read_text(encoding="utf-8"))
    slice_manifest = json.loads(slice_path.read_text(encoding="utf-8"))

    samples = [s for s in slice_manifest["samples"] if s["id"] in raw_results]
    for s in samples:
        raw_results[s["id"]]["autopsy_bucket"] = s["autopsy_bucket"]

    policies = [
        "raw",
        "F1_cd3s",
        "F1_cd6s",
        "F1_cd10s",
        "F1_cd15s",
        "F2_monotonic",
        "F1F2_cd3s",
        "F1F2_cd6s",
        "F1F2_cd10s",
        "F1F2_cd15s",
        "F3_phcm_all",
        "F3_phcm_semantic",
    ]

    eval_by_policy: dict[str, list[dict[str, Any]]] = {}
    preds_by_policy: dict[str, dict[str, dict[str, Any]]] = {}
    f3_abstention_stats: dict[str, dict[str, int]] = {}

    for pol in policies:
        evals: list[dict[str, Any]] = []
        pmap: dict[str, dict[str, Any]] = {}
        agg_stats = {"kept": 0, "abstained": 0, "no_phcm_yet": 0}
        for s in samples:
            sid = s["id"]
            vid = s["video_id"]
            phcm_ev = phcm_traces.get(vid, {}).get("events", [])
            mod_pred, st = _apply_policy(raw_results[sid], phcm_ev, pol)
            pmap[sid] = mod_pred
            evals.append(evaluate_sample_exact(mod_pred, tolerance=3.0))
            for k in agg_stats:
                agg_stats[k] += st[k]
        eval_by_policy[pol] = evals
        preds_by_policy[pol] = pmap
        if pol.startswith("F3_"):
            f3_abstention_stats[pol] = agg_stats

    # Slice definitions
    slices = {
        "B1_visual_only": lambda r: r["autopsy_bucket"] == "B1_visual_only",
        "B2_long_180s": lambda r: r["autopsy_bucket"] == "B2_long_180s",
        "B1_B2_visual": lambda r: r["autopsy_bucket"] in ("B1_visual_only", "B2_long_180s"),
        "B1_B2_counting": lambda r: (
            r["autopsy_bucket"] in ("B1_visual_only", "B2_long_180s")
            and r["task"] in MONOTONIC_COUNT_TASKS
        ),
    }

    summary: dict[str, dict[str, Any]] = {}
    for pol in policies:
        summary[pol] = {}
        for sl_name, pred_fn in slices.items():
            cand_rows = [r for r in eval_by_policy[pol] if pred_fn(r)]
            raw_rows = [r for r in eval_by_policy["raw"] if pred_fn(r)]
            summary[pol][sl_name] = _paired_video_bootstrap(cand_rows, raw_rows, n_boot=n_boot, seed=0)
        b12_rows = [r for r in eval_by_policy[pol] if r["autopsy_bucket"] in ("B1_visual_only", "B2_long_180s")]
        summary[pol]["B1_B2_horizon_180s"] = _horizon_180_metrics(b12_rows, preds_by_policy[pol])

    # Inspect the 6 triaged failure_cases_20 traces across key policies
    check_policies = ["raw", "F1_cd6s", "F1_cd10s", "F1_cd15s", "F2_monotonic", "F1F2_cd10s", "F3_phcm_all", "F3_phcm_semantic"]
    triaged_report: list[dict[str, Any]] = []
    for sid, t_gt, fclass in TRIAGED_CASES:
        rec: dict[str, Any] = {"sample_id": sid, "t_gt": t_gt, "failure_class": fclass, "by_policy": {}}
        for pol in check_policies:
            ev = next(r for r in eval_by_policy[pol] if r["id"] == sid)
            gt_det = next(
                (d for d in ev["gt_failure_details"] if abs(float(d["t_gt"]) - t_gt) < 1e-6),
                None,
            )
            rec["by_policy"][pol] = {
                "num_emits": ev["num_emits"],
                "num_gt": ev["num_gt"],
                "time_recall": round(ev["time_recall"], 4),
                "content_accuracy": round(ev["content_accuracy"], 4),
                "joint_f1": round(ev["joint_f1"], 4),
                "target_gt_status": gt_det["status"] if gt_det else "unknown",
                "target_gt_emit": gt_det["emit"]["raw"] if (gt_det and gt_det["emit"]) else None,
            }
        triaged_report.append(rec)

    payload = {
        "n_boot": n_boot,
        "policies": summary,
        "f3_abstention_stats": f3_abstention_stats,
        "triaged_6_traces": triaged_report,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--phcm", type=Path, required=True)
    parser.add_argument("--slice-manifest", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--n-boot", type=int, default=2000)
    args = parser.parse_args()

    res = run_offline_pregate(
        results_path=args.results,
        phcm_path=args.phcm,
        slice_path=args.slice_manifest,
        out_json=args.out_json,
        n_boot=args.n_boot,
    )
    for sl in ("B1_visual_only", "B2_long_180s", "B1_B2_visual", "B1_B2_counting"):
        print(f"\n=== {sl} ===")
        for pol, d in res["policies"].items():
            m = d[sl]
            print(
                f"  {pol:17s} | emits={m['num_emits']:3d} | "
                f"TimeP={m['time_precision']*100:5.1f}% TimeR={m['time_recall']*100:5.1f}% "
                f"(dR={m['delta_time_recall']*100:+5.1f}pp) | "
                f"TimeF1={m['time_f1']*100:5.1f}% | ContAcc={m['content_accuracy']*100:5.1f}% | "
                f"JointF1={m['joint_f1']*100:5.1f}% [{m['joint_f1_ci'][0]*100:4.1f},{m['joint_f1_ci'][1]*100:4.1f}] "
                f"(dJF1={m['delta_joint_f1']*100:+5.1f}pp [{m['delta_joint_f1_ci'][0]*100:+5.1f},{m['delta_joint_f1_ci'][1]*100:+5.1f}])"
            )
    print("\n=== B1+B2 HORIZON 180s+ ===")
    for pol, d in res["policies"].items():
        h = d["B1_B2_horizon_180s"]
        print(
            f"  {pol:17s} | emits={h['num_emits']:3d} gt={h['num_gt']:2d} | "
            f"TimeR={h['time_recall']*100:5.1f}% TimeF1={h['time_f1']*100:5.1f}% "
            f"ContAcc={h['content_accuracy']*100:5.1f}% JointF1={h['joint_f1']*100:5.1f}%"
        )
    print("\n=== F3 ABSTENTION STATS ===")
    print(json.dumps(res["f3_abstention_stats"], indent=2))
    print("\n=== 6 TRIAGED FAILURE TRACES ===")
    for tr in res["triaged_6_traces"]:
        print(f"\n{tr['sample_id']} (t_gt={tr['t_gt']}s, {tr['failure_class']})")
        for pol, v in tr["by_policy"].items():
            print(
                f"  {pol:17s}: emits={v['num_emits']:2d}/{v['num_gt']} "
                f"TimeR={v['time_recall']*100:5.1f}% ContAcc={v['content_accuracy']*100:5.1f}% "
                f"JointF1={v['joint_f1']*100:5.1f}% | target={v['target_gt_status']} ({v['target_gt_emit']})"
            )


if __name__ == "__main__":
    main()
