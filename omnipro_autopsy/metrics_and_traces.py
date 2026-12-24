"""Autopsy metrics, video-bootstrap CIs, false-alarm separation, 20 failure traces, and 3 diagnostic plots."""

from __future__ import annotations

import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from .constants import LOCAL_EXACT_TASKS, TASK_CONTENT_KIND

_REGIONS = {
    "top-left", "top-center", "top-right",
    "center-left", "center", "center-right",
    "bottom-left", "bottom-center", "bottom-right",
}


def parse_streaming_output_local(raw: str, task: str) -> dict[str, Any]:
    """Exact parity with OmniPro utils/online_parser.py."""
    if raw is None or not str(raw).strip():
        return {"raw": raw, "payload": None, "valid": False}
    payload = str(raw).strip()
    out: dict[str, Any] = {"raw": raw, "payload": payload, "valid": True}
    if task == "explicit_target_grounding":
        t = payload.lower()
        pos = None
        m = re.search(r"position\s*:\s*([\w\-]+)", t)
        if m and m.group(1).strip() in _REGIONS:
            pos = m.group(1).strip()
        if pos is None:
            for r in sorted(_REGIONS, key=len, reverse=True):
                if r in t:
                    pos = r
                    break
        out["position"] = pos
        desc = re.sub(r"position\s*:\s*[\w\-]+", "", payload, flags=re.IGNORECASE).rstrip(". ").strip()
        out["description"] = desc if desc else payload
    elif task in ("snapshot_counting", "cumulative_counting", "dedup_counting"):
        cleaned = re.sub(r"\b\d{1,2}:\d{2}(?::\d{2})?\b", " ", payload)
        m = re.search(r"-?\d+", cleaned)
        out["count"] = int(m.group(0)) if m else None
        if out["count"] is None:
            out["valid"] = False
    elif task == "realtime_state_monitor":
        out["state"] = payload.strip("'\"").lower()
    else:
        out["description"] = payload
    return out


def _score_content_local(task: str, emit: dict[str, Any], gt: dict[str, Any]) -> bool:
    kind = TASK_CONTENT_KIND.get(task, "time_only")
    if kind == "time_only":
        return True
    parsed = emit.get("parsed")
    if not parsed or ("valid" not in parsed):
        parsed = parse_streaming_output_local(emit.get("raw", ""), task)
    if not parsed.get("valid", False):
        return False
    if kind == "position":
        pp = (parsed.get("position") or "").lower().strip()
        gp = (gt.get("position") or "").lower().strip()
        return bool(pp and gp and pp == gp)
    if kind == "count":
        pc, gc = parsed.get("count"), gt.get("count")
        return pc is not None and gc is not None and int(pc) == int(gc)
    if kind == "state":
        ps = (parsed.get("state") or "").lower().strip()
        gs = (gt.get("state_to") or gt.get("state") or "").lower().strip()
        return bool(ps and gs and ps == gs)
    return False


def match_emits_to_gt(
    emits: list[dict[str, Any]],
    gts: list[dict[str, Any]],
    tolerance: float = 3.0,
) -> tuple[list[tuple[int, int, float]], list[int], list[int]]:
    """Exact greedy 1-to-1 matching from OmniPro metrics/online/scorer.py."""
    emit_times = [float(e["t_sec"]) for e in emits]
    gt_times = [float(g.get("trigger_time_sec", 0.0)) for g in gts]
    pairs = []
    for i, et in enumerate(emit_times):
        for j, gt in enumerate(gt_times):
            dt = abs(et - gt)
            if dt <= tolerance:
                pairs.append((dt, i, j))
    pairs.sort()
    used_e, used_g = set(), set()
    matches = []
    for dt, i, j in pairs:
        if i in used_e or j in used_g:
            continue
        matches.append((i, j, dt))
        used_e.add(i)
        used_g.add(j)
    return (
        matches,
        [i for i in range(len(emits)) if i not in used_e],
        [j for j in range(len(gts)) if j not in used_g],
    )


def evaluate_sample_exact(sample_pred: dict[str, Any], tolerance: float = 3.0) -> dict[str, Any]:
    """Score one sample identically to OmniPro online scorer + failure mode classification."""
    task = sample_pred["task"]
    emits = sample_pred.get("predictions", [])
    gts = sample_pred.get("ground_truth", [])
    matches, un_e, un_g = match_emits_to_gt(emits, gts, tolerance=tolerance)

    tp_time = len(matches)
    fp = len(un_e)
    fn = len(un_g)
    tp_content = 0
    per_match = []
    matched_gt_status: dict[int, str] = {}
    for i, j, dt in matches:
        ok = _score_content_local(task, emits[i], gts[j])
        if ok:
            tp_content += 1
            matched_gt_status[j] = "TP_joint"
        else:
            matched_gt_status[j] = "right_time_wrong_content"
        per_match.append({"emit_idx": i, "gt_idx": j, "dt": dt, "content_ok": bool(ok)})

    # Classify unmatched GTs as late_or_early_timing vs missed_trigger using (3s, 15s]
    un_e_set = set(un_e)
    gt_failure_details = []
    near_miss_pairs = []
    for j in un_g:
        gt_t = float(gts[j].get("trigger_time_sec", 0.0))
        for i in un_e:
            dt = abs(float(emits[i]["t_sec"]) - gt_t)
            if tolerance < dt <= 15.0:
                near_miss_pairs.append((dt, i, j))
    near_miss_pairs.sort()
    used_near_e, used_near_g = set(), set()
    gt_to_near_e: dict[int, tuple[int, float]] = {}
    for dt, i, j in near_miss_pairs:
        if i not in used_near_e and j not in used_near_g:
            used_near_e.add(i)
            used_near_g.add(j)
            gt_to_near_e[j] = (i, dt)

    for j, gt in enumerate(gts):
        gt_t = float(gt.get("trigger_time_sec", 0.0))
        if j in matched_gt_status:
            st = matched_gt_status[j]
            match_rec = [m for m in per_match if m["gt_idx"] == j][0]
            e_rec = emits[match_rec["emit_idx"]]
        elif j in gt_to_near_e:
            st = "late_or_early_timing"
            ei, _ = gt_to_near_e[j]
            e_rec = emits[ei]
        else:
            st = "missed_trigger"
            e_rec = None
        gt_failure_details.append(
            {
                "gt_idx": j,
                "t_gt": gt_t,
                "status": st,
                "emit": e_rec,
                "gt": gt,
            }
        )

    time_p = tp_time / (tp_time + fp) if (tp_time + fp) > 0 else 0.0
    time_r = tp_time / (tp_time + fn) if (tp_time + fn) > 0 else 0.0
    time_f1 = 2 * time_p * time_r / (time_p + time_r) if (time_p + time_r) > 0 else 0.0
    content_acc = tp_content / tp_time if tp_time > 0 else 0.0
    joint_p = tp_content / (tp_time + fp) if (tp_time + fp) > 0 else 0.0
    joint_r = tp_content / (tp_time + fn) if (tp_time + fn) > 0 else 0.0
    joint_f1 = 2 * joint_p * joint_r / (joint_p + joint_r) if (joint_p + joint_r) > 0 else 0.0

    return {
        "id": sample_pred["id"],
        "video_id": sample_pred["video_id"],
        "task": task,
        "autopsy_bucket": sample_pred.get("autopsy_bucket"),
        "num_emits": len(emits),
        "num_gt": len(gts),
        "tp_time": tp_time,
        "tp_content": tp_content,
        "fp": fp,
        "fn": fn,
        "content_scored": tp_time,
        "time_precision": time_p,
        "time_recall": time_r,
        "time_f1": time_f1,
        "content_accuracy": content_acc,
        "joint_f1": joint_f1,
        "per_match": per_match,
        "unmatched_emit_indices": un_e,
        "unmatched_gt_indices": un_g,
        "gt_failure_details": gt_failure_details,
    }


def _micro_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    tp_t = sum(r["tp_time"] for r in rows)
    tp_c = sum(r["tp_content"] for r in rows)
    fp = sum(r["fp"] for r in rows)
    fn = sum(r["fn"] for r in rows)
    cs = sum(r["content_scored"] for r in rows)
    tp = tp_t / (tp_t + fp) if (tp_t + fp) > 0 else 0.0
    tr = tp_t / (tp_t + fn) if (tp_t + fn) > 0 else 0.0
    tf1 = 2 * tp * tr / (tp + tr) if (tp + tr) > 0 else 0.0
    cacc = tp_c / cs if cs > 0 else 0.0
    jp = tp_c / (tp_t + fp) if (tp_t + fp) > 0 else 0.0
    jr = tp_c / (tp_t + fn) if (tp_t + fn) > 0 else 0.0
    jf1 = 2 * jp * jr / (jp + jr) if (jp + jr) > 0 else 0.0
    return {
        "n_samples": len(rows),
        "num_gt": sum(r["num_gt"] for r in rows),
        "num_emits": sum(r["num_emits"] for r in rows),
        "tp_time": tp_t,
        "tp_content": tp_c,
        "fp": fp,
        "fn": fn,
        "time_precision": tp,
        "time_recall": tr,
        "time_f1": tf1,
        "content_accuracy": cacc,
        "joint_f1": jf1,
    }


def _horizon_bin(t_sec: float) -> str:
    if t_sec < 60.0:
        return "0-60s"
    if t_sec < 180.0:
        return "60-180s"
    return "180s+"


def causal_running_zscore(arr: np.ndarray) -> np.ndarray:
    """Strictly causal expanding z-score using arr[1:t+1] (zero future leakage; t=0 mapped to 0)."""
    x = np.asarray(arr, dtype=np.float64)
    z = np.zeros_like(x)
    if x.size <= 1:
        return z
    # Expanding Welford mean/M2 strictly over causal steps u = 1..t
    mean = 0.0
    m2 = 0.0
    count = 0
    for t in range(1, x.size):
        val = float(x[t])
        count += 1
        delta = val - mean
        mean += delta / count
        delta2 = val - mean
        m2 += delta * delta2
        var = (m2 / count) if count >= 2 else 0.0
        sd = float(np.sqrt(max(var, 0.0))) + 1e-6
        z[t] = 0.0 if count < 3 else (val - mean) / sd
    return z.astype(np.float32)


def full_video_zscore(arr: np.ndarray) -> np.ndarray:
    x = np.asarray(arr, dtype=np.float64)
    if x.size <= 1:
        return np.zeros_like(x, dtype=np.float32)
    mu = float(np.mean(x[1:]))
    sd = float(np.std(x[1:])) + 1e-6
    z = np.zeros_like(x, dtype=np.float32)
    z[1:] = ((x[1:] - mu) / sd).astype(np.float32)
    return z


def exact_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float | None:
    """Fast exact AUROC using average-rank Mann-Whitney formula."""
    y = np.asarray(y_true, dtype=np.int8)
    s = np.asarray(y_score, dtype=np.float64)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    ranks = np.empty_like(s_sorted)
    i = 0
    n = s_sorted.size
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[i:j] = avg_rank
        i = j
    inv_ranks = np.empty_like(ranks)
    inv_ranks[order] = ranks
    sum_pos = float(np.sum(inv_ranks[y == 1]))
    return (sum_pos - 0.5 * n_pos * (n_pos + 1)) / (n_pos * n_neg)


def exact_auprc(y_true: np.ndarray, y_score: np.ndarray) -> float | None:
    y = np.asarray(y_true, dtype=np.int8)
    s = np.asarray(y_score, dtype=np.float64)
    n_pos = int(np.sum(y == 1))
    if n_pos == 0 or y.size == 0:
        return None
    order = np.argsort(-s, kind="mergesort")
    y_sorted = y[order]
    tp_cum = np.cumsum(y_sorted)
    prec = tp_cum / (np.arange(y_sorted.size, dtype=np.float64) + 1.0)
    return float(np.sum(prec[y_sorted == 1]) / n_pos)


def video_bootstrap_ci(
    video_items: list[tuple[np.ndarray, dict[str, np.ndarray]]],
    signal_name: str,
    metric_fn,
    n_boot: int = 1000,
    seed: int = 0,
    delta_baseline: str | None = None,
) -> dict[str, Any]:
    """Compute pooled metric and 95% video-cluster bootstrap CI."""
    if not video_items:
        return {"value": None, "ci_low": None, "ci_high": None, "n_videos": 0, "n_pos": 0, "n_neg": 0}
    y_all = np.concatenate([y for y, _ in video_items])
    s_all = np.concatenate([sig[signal_name] for _, sig in video_items])
    val = metric_fn(y_all, s_all)
    if val is None:
        return {
            "value": None,
            "ci_low": None,
            "ci_high": None,
            "n_videos": len(video_items),
            "n_pos": int(np.sum(y_all == 1)),
            "n_neg": int(np.sum(y_all == 0)),
        }
    base_val = None
    delta_val = None
    if delta_baseline:
        sb_all = np.concatenate([sig[delta_baseline] for _, sig in video_items])
        base_val = metric_fn(y_all, sb_all)
        if base_val is not None:
            delta_val = val - base_val

    rng = np.random.default_rng(seed)
    n_v = len(video_items)
    boot_vals = []
    boot_deltas = []
    for _ in range(n_boot):
        idxs = rng.integers(0, n_v, size=n_v)
        yb = np.concatenate([video_items[k][0] for k in idxs])
        sb = np.concatenate([video_items[k][1][signal_name] for k in idxs])
        mv = metric_fn(yb, sb)
        if mv is not None:
            boot_vals.append(mv)
            if delta_baseline:
                sbb = np.concatenate([video_items[k][1][delta_baseline] for k in idxs])
                mb = metric_fn(yb, sbb)
                if mb is not None:
                    boot_deltas.append(mv - mb)

    out = {
        "value": round(float(val), 4),
        "ci_low": round(float(np.percentile(boot_vals, 2.5)), 4) if boot_vals else None,
        "ci_high": round(float(np.percentile(boot_vals, 97.5)), 4) if boot_vals else None,
        "n_videos": n_v,
        "n_pos": int(np.sum(y_all == 1)),
        "n_neg": int(np.sum(y_all == 0)),
    }
    if delta_baseline:
        out[f"delta_vs_{delta_baseline}"] = round(float(delta_val), 4) if delta_val is not None else None
        out[f"delta_vs_{delta_baseline}_ci_low"] = round(float(np.percentile(boot_deltas, 2.5)), 4) if boot_deltas else None
        out[f"delta_vs_{delta_baseline}_ci_high"] = round(float(np.percentile(boot_deltas, 97.5)), 4) if boot_deltas else None
    return out


def _distribution_summary(vals: np.ndarray) -> dict[str, Any]:
    if vals.size == 0:
        return {"n": 0, "mean": None, "median": None, "p25": None, "p75": None}
    return {
        "n": int(vals.size),
        "mean": round(float(np.mean(vals)), 4),
        "median": round(float(np.median(vals)), 4),
        "p25": round(float(np.percentile(vals, 25)), 4),
        "p75": round(float(np.percentile(vals, 75)), 4),
    }


def _select_20_failure_cases(
    evaluated_samples: list[dict[str, Any]],
    raw_predictions: dict[str, dict[str, Any]],
    phcm_traces: dict[str, dict[str, Any]],
    z_signals: dict[str, dict[str, np.ndarray]],
) -> list[dict[str, Any]]:
    """Deterministically extract 20 representative failure traces: 10 B1/B2, 5 B2>=180s, 5 B3 audio."""
    candidates: list[dict[str, Any]] = []
    for ev in evaluated_samples:
        sid = ev["id"]
        vid = ev["video_id"]
        pred = raw_predictions[sid]
        bucket = ev["autopsy_bucket"]
        phcm_events = phcm_traces.get(vid, {}).get("events", [])
        zmap = z_signals.get(vid, {})

        for det in ev["gt_failure_details"]:
            if det["status"] == "TP_joint":
                continue
            t_gt = float(det["t_gt"])
            t_i = int(round(t_gt))
            sig_at_gt = {}
            sig_peak = {}
            for sname in ("vjepa_surprise", "vjepa_shift", "audio_jepa_shift", "pix_diff", "aud_rms"):
                arr = zmap.get(sname)
                if arr is None or arr.size == 0:
                    sig_at_gt[sname] = None
                    sig_peak[sname] = None
                    continue
                ti_clip = min(max(t_i, 0), arr.size - 1)
                lo = max(0, ti_clip - 3)
                hi = min(arr.size, ti_clip + 4)
                sig_at_gt[sname] = round(float(arr[ti_clip]), 3)
                sig_peak[sname] = round(float(np.max(arr[lo:hi])), 3)

            prev_phcm = [
                {
                    "kind": p["kind"],
                    "start": p["start"],
                    "end": p["end"],
                    "text": p["text"],
                }
                for p in phcm_events
                if float(p["end"]) <= t_gt + 1.0
            ][-3:]

            e_rec = det["emit"]
            candidates.append(
                {
                    "sample_id": sid,
                    "video_id": vid,
                    "autopsy_bucket": bucket,
                    "task": ev["task"],
                    "question": pred.get("question", ""),
                    "gt_trigger_sec": t_gt,
                    "gt_response": det["gt"].get("response"),
                    "gt_event_description": det["gt"].get("event_description"),
                    "gt_trigger_type": det["gt"].get("trigger_type"),
                    "failure_mode": det["status"],
                    "onestreamer_output": e_rec.get("raw") if e_rec else None,
                    "onestreamer_t_sec": e_rec.get("t_sec") if e_rec else None,
                    "last_3_phcm_before_t_gt": prev_phcm,
                    "z_at_t_gt": sig_at_gt,
                    "z_peak_win3s": sig_peak,
                }
            )

    def _pick_diverse(pool: list[dict[str, Any]], k: int, used: set[tuple[str, float]]) -> list[dict[str, Any]]:
        out = []
        by_task = defaultdict(list)
        for c in sorted(pool, key=lambda x: (x["sample_id"], x["gt_trigger_sec"])):
            if (c["sample_id"], c["gt_trigger_sec"]) not in used:
                by_task[c["task"]].append(c)
        tasks = [t for t in LOCAL_EXACT_TASKS if by_task[t]]
        idx_map = {t: 0 for t in tasks}
        while len(out) < k and tasks:
            prog = False
            for t in tasks:
                if len(out) >= k:
                    break
                if idx_map[t] < len(by_task[t]):
                    c = by_task[t][idx_map[t]]
                    idx_map[t] += 1
                    used.add((c["sample_id"], c["gt_trigger_sec"]))
                    out.append(c)
                    prog = True
            if not prog:
                break
        # Fill remaining if task diversity exhausted
        if len(out) < k:
            for c in sorted(pool, key=lambda x: (x["sample_id"], x["gt_trigger_sec"])):
                if len(out) >= k:
                    break
                key = (c["sample_id"], c["gt_trigger_sec"])
                if key not in used:
                    used.add(key)
                    out.append(c)
        return out

    used_keys: set[tuple[str, float]] = set()
    # 5 Long 180s+ from B2 first
    pick_long = _pick_diverse(
        [c for c in candidates if c["autopsy_bucket"] == "B2_long_180s" and c["gt_trigger_sec"] >= 180.0],
        5,
        used_keys,
    )
    # 5 from B3 audio_sound
    pick_b3 = _pick_diverse(
        [c for c in candidates if c["autopsy_bucket"] == "B3_audio_sound"],
        5,
        used_keys,
    )
    # 10 from B1/B2 visual-only
    pick_b12 = _pick_diverse(
        [c for c in candidates if c["autopsy_bucket"] in ("B1_visual_only", "B2_long_180s")],
        10,
        used_keys,
    )
    selected = pick_b12 + pick_long + pick_b3
    # If fewer than 20 due to high performance or small test set, pad cleanly
    if len(selected) < 20:
        selected.extend(_pick_diverse(candidates, 20 - len(selected), used_keys))
    return selected[:20]


def _render_plots(
    out_dir: Path,
    metrics: dict[str, Any],
    z_signals: dict[str, dict[str, np.ndarray]],
    raw_predictions: dict[str, dict[str, Any]],
    failure_cases: list[dict[str, Any]],
) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plot_files = []

    # Plot 1: OneStreamer-4B Time F1 & Joint F1 by 7 local tasks + timeline horizon
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))
    tasks = [t for t in LOCAL_EXACT_TASKS if t in metrics["onestreamer_by_task"]]
    short_names = [t.replace("instant_event_alert", "IEA").replace("semantic_condition_alert", "SCA")
                   .replace("explicit_target_grounding", "ETG").replace("snapshot_counting", "SOC")
                   .replace("cumulative_counting", "CC").replace("dedup_counting", "DC")
                   .replace("realtime_state_monitor", "RSM") for t in tasks]
    tf1 = [metrics["onestreamer_by_task"][t]["time_f1"] * 100 for t in tasks]
    jf1 = [metrics["onestreamer_by_task"][t]["joint_f1"] * 100 for t in tasks]
    x = np.arange(len(tasks))
    ax1.bar(x - 0.18, tf1, width=0.36, label="Time F1 (%)", color="#2b6cb0")
    ax1.bar(x + 0.18, jf1, width=0.36, label="Joint F1 (%)", color="#dd6b20")
    ax1.set_xticks(x)
    ax1.set_xticklabels(short_names, rotation=20)
    ax1.set_ylabel("F1 (%)")
    ax1.set_ylim(0, 100)
    ax1.set_title("OneStreamer-4B by Local Task (Buckets 1+2 Visual)")
    ax1.legend(frameon=False)
    ax1.grid(axis="y", alpha=0.25)

    horizons = ["0-60s", "60-180s", "180s+"]
    htf1 = [metrics["onestreamer_by_horizon"].get(h, {}).get("time_f1", 0.0) * 100 for h in horizons]
    hjf1 = [metrics["onestreamer_by_horizon"].get(h, {}).get("joint_f1", 0.0) * 100 for h in horizons]
    xh = np.arange(len(horizons))
    ax2.bar(xh - 0.18, htf1, width=0.36, label="Time F1 (%)", color="#2b6cb0")
    ax2.bar(xh + 0.18, hjf1, width=0.36, label="Joint F1 (%)", color="#dd6b20")
    ax2.set_xticks(xh)
    ax2.set_xticklabels(horizons)
    ax2.set_ylabel("F1 (%)")
    ax2.set_ylim(0, 100)
    ax2.set_title("OneStreamer-4B by Trigger Horizon (Buckets 1+2)")
    ax2.legend(frameon=False)
    ax2.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    p1 = "plot_onestreamer_f1.png"
    fig.savefig(out_dir / p1, dpi=160)
    plt.close(fig)
    plot_files.append(p1)

    # Plot 2: JEPA vs Trivial Controls AUROC bar chart with 95% bootstrap CIs
    fig, ax = plt.subplots(figsize=(11, 5.0))
    strata = ["B1_visual_only", "B2_long_180s", "B3_audio_sound", "onestreamer_failed_triggers"]
    strata_lbl = ["B1 Visual-Only", "B2 Long 180s+", "B3 Visual+Sound", "OneStreamer Missed/Wrong"]
    sigs = ["pix_diff", "vjepa_shift", "vjepa_surprise", "aud_rms", "audio_jepa_shift"]
    colors = ["#718096", "#3182ce", "#1a365d", "#a0aec0", "#38a169"]
    xg = np.arange(len(strata))
    width = 0.15
    for si, (sname, col) in enumerate(zip(sigs, colors)):
        vals, err_lo, err_hi = [], [], []
        for st in strata:
            rec = metrics["microscope_auroc"].get(st, {}).get(sname, {})
            v = rec.get("value")
            lo = rec.get("ci_low")
            hi = rec.get("ci_high")
            if v is None:
                vals.append(0.5)
                err_lo.append(0.0)
                err_hi.append(0.0)
            else:
                vals.append(v)
                err_lo.append(max(0.0, v - (lo if lo is not None else v)))
                err_hi.append(max(0.0, (hi if hi is not None else v) - v))
        offset = (si - 2) * width
        ax.bar(xg + offset, vals, width=width, label=sname, color=col, yerr=[err_lo, err_hi], capsize=2.5)
    ax.axhline(0.5, ls="--", color="black", lw=1.0, alpha=0.6)
    ax.set_xticks(xg)
    ax.set_xticklabels(strata_lbl)
    ax.set_ylim(0.35, 0.95)
    ax.set_ylabel("Trigger-Window AUROC (±3s, 95% Video Bootstrap CI)")
    ax.set_title("Continuous Predictive Signals vs. Trivial Change Detectors (Strictly Causal)")
    ax.legend(ncol=3, frameon=False, loc="upper left")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    p2 = "plot_microscope_auroc.png"
    fig.savefig(out_dir / p2, dpi=160)
    plt.close(fig)
    plot_files.append(p2)

    # Plot 3: 4 example per-second timeline traces
    examples = []
    seen_sid = set()
    for b_pref in ("B1_visual_only", "B2_long_180s", "B3_audio_sound"):
        match = next((c for c in failure_cases if c["autopsy_bucket"] == b_pref and c["sample_id"] not in seen_sid), None)
        if match:
            seen_sid.add(match["sample_id"])
            examples.append(match)
    # 4th: episode with most FP false alarms
    fp_sorted = sorted(
        raw_predictions.values(),
        key=lambda p: len(match_emits_to_gt(p.get("predictions", []), p.get("ground_truth", []), 3.0)[1]),
        reverse=True,
    )
    for fp_p in fp_sorted:
        if fp_p["id"] not in seen_sid:
            examples.append({"sample_id": fp_p["id"], "video_id": fp_p["video_id"], "autopsy_bucket": fp_p["autopsy_bucket"], "task": fp_p["task"], "failure_mode": "false_alarm_trace"})
            break

    fig, axes = plt.subplots(len(examples), 1, figsize=(12, 3.0 * max(1, len(examples))), squeeze=False)
    for idx, ex in enumerate(examples):
        ax = axes[idx, 0]
        sid = ex["sample_id"]
        vid = ex["video_id"]
        pred = raw_predictions[sid]
        zm = z_signals.get(vid, {})
        ts = np.arange(len(zm.get("vjepa_surprise", [])))
        if ts.size > 0:
            ax.plot(ts, zm["vjepa_surprise"], label="V-JEPA2.1 Surprise (z)", color="#1a365d", lw=1.3)
            ax.plot(ts, zm["vjepa_shift"], label="V-JEPA2.1 Shift (z)", color="#3182ce", lw=1.0, alpha=0.8)
            ax.plot(ts, zm["pix_diff"], label="pix_diff (z)", color="#718096", lw=0.9, alpha=0.7)
            if ex.get("autopsy_bucket") == "B3_audio_sound" and "audio_jepa_shift" in zm:
                ax.plot(ts, zm["audio_jepa_shift"], label="Audio-JEPA Shift (z)", color="#38a169", lw=1.2)
        for gt_i, gt in enumerate(pred.get("ground_truth", [])):
            t_gt = float(gt.get("trigger_time_sec", 0.0))
            ax.axvline(t_gt, color="#38a169", ls="-", lw=1.5, alpha=0.8, label="GT Trigger" if gt_i == 0 else None)
        for e_i, em in enumerate(pred.get("predictions", [])):
            ax.axvline(float(em["t_sec"]), color="#e53e3e", ls="--", lw=1.2, alpha=0.8, label="OneStreamer Emit" if e_i == 0 else None)
        ax.set_title(f"{ex.get('autopsy_bucket')} | {vid} | {ex.get('task')} | {ex.get('failure_mode')}")
        ax.set_ylabel("Causal z-score")
        ax.set_xlabel("Time (s)")
        ax.grid(alpha=0.2)
        if idx == 0:
            ax.legend(ncol=5, fontsize=8, frameon=False, loc="upper right")
    fig.tight_layout()
    p3 = "plot_timeline_traces.png"
    fig.savefig(out_dir / p3, dpi=160)
    plt.close(fig)
    plot_files.append(p3)

    return plot_files


def run_scoring_and_export(
    samples: list[dict[str, Any]],
    raw_predictions: dict[str, dict[str, Any]],
    phcm_traces: dict[str, dict[str, Any]],
    signals: dict[str, dict[str, np.ndarray]],
    out_dir: Path,
    n_boot: int = 1000,
) -> dict[str, Any]:
    """Compute all 4 autopsy measurements, 20 failure traces, and 3 diagnostic plots."""
    out_dir.mkdir(parents=True, exist_ok=True)
    evaluated = [evaluate_sample_exact(raw_predictions[s["id"]], tolerance=3.0) for s in samples if s["id"] in raw_predictions]

    # Measurement 1: OneStreamer breakdown
    by_bucket = {
        b: _micro_metrics([r for r in evaluated if r["autopsy_bucket"] == b])
        for b in ("B1_visual_only", "B2_long_180s", "B3_audio_sound")
    }
    vis_primary = [r for r in evaluated if r["autopsy_bucket"] in ("B1_visual_only", "B2_long_180s")]
    by_bucket["B1_B2_visual_primary"] = _micro_metrics(vis_primary)
    by_bucket["overall_all"] = _micro_metrics(evaluated)

    by_task = {
        t: _micro_metrics([r for r in vis_primary if r["task"] == t])
        for t in LOCAL_EXACT_TASKS
        if any(r["task"] == t for r in vis_primary)
    }

    # Horizon breakdown on B1+B2 visual primary
    by_horizon: dict[str, dict[str, Any]] = {}
    for h in ("0-60s", "60-180s", "180s+"):
        tp_t = tp_c = fn = fp = 0
        for ev in vis_primary:
            pred = raw_predictions[ev["id"]]
            emits = pred.get("predictions", [])
            for det in ev["gt_failure_details"]:
                if _horizon_bin(det["t_gt"]) != h:
                    continue
                if det["status"] == "TP_joint":
                    tp_t += 1
                    tp_c += 1
                elif det["status"] == "right_time_wrong_content":
                    tp_t += 1
                else:
                    fn += 1
            for ei in ev["unmatched_emit_indices"]:
                if _horizon_bin(float(emits[ei]["t_sec"])) == h:
                    fp += 1
        tp = tp_t / (tp_t + fp) if (tp_t + fp) > 0 else 0.0
        tr = tp_t / (tp_t + fn) if (tp_t + fn) > 0 else 0.0
        tf1 = 2 * tp * tr / (tp + tr) if (tp + tr) > 0 else 0.0
        jp = tp_c / (tp_t + fp) if (tp_t + fp) > 0 else 0.0
        jr = tp_c / (tp_t + fn) if (tp_t + fn) > 0 else 0.0
        jf1 = 2 * jp * jr / (jp + jr) if (jp + jr) > 0 else 0.0
        by_horizon[h] = {
            "tp_time": tp_t, "tp_content": tp_c, "fp": fp, "fn": fn,
            "time_precision": tp, "time_recall": tr, "time_f1": tf1, "joint_f1": jf1,
        }

    # Failure mode taxonomy
    failure_taxonomy: dict[str, Counter] = defaultdict(Counter)
    for ev in evaluated:
        b = ev["autopsy_bucket"]
        for det in ev["gt_failure_details"]:
            failure_taxonomy[b][det["status"]] += 1
            if b in ("B1_visual_only", "B2_long_180s"):
                failure_taxonomy["B1_B2_visual_primary"][det["status"]] += 1
        failure_taxonomy[b]["false_alarm_over_trigger"] += len(ev["unmatched_emit_indices"])
        if b in ("B1_visual_only", "B2_long_180s"):
            failure_taxonomy["B1_B2_visual_primary"]["false_alarm_over_trigger"] += len(ev["unmatched_emit_indices"])

    # PHCM memory telemetry + GT keyword coverage vs OneStreamer success/failure
    phcm_stats = _summarize_phcm(samples, evaluated, phcm_traces, raw_predictions)

    # Measurement 2: Strictly causal running z-scores & AUROC/AUPRC with 1000-boot CIs
    z_signals: dict[str, dict[str, np.ndarray]] = {}
    full_z_signals: dict[str, dict[str, np.ndarray]] = {}
    sig_keys = ("pix_diff", "aud_rms", "aud_flux", "vjepa_shift", "vjepa_surprise", "vjepa_surprise_l2", "audio_jepa_shift")
    for vid, smap in signals.items():
        z_signals[vid] = {k: causal_running_zscore(smap[k]) for k in sig_keys if k in smap}
        full_z_signals[vid] = {k: full_video_zscore(smap[k]) for k in sig_keys if k in smap}

    # Build per-video frame label vectors
    strata_items: dict[str, list[tuple[np.ndarray, dict[str, np.ndarray]]]] = defaultdict(list)
    fa_collect: dict[str, dict[str, list[float]]] = {
        "true_gt_window": defaultdict(list),
        "onestreamer_false_alarm": defaultdict(list),
        "quiet_wait": defaultdict(list),
    }

    for ev in evaluated:
        vid = ev["video_id"]
        sid = ev["id"]
        if vid not in z_signals:
            continue
        zm = z_signals[vid]
        if not zm:
            continue
        n_ticks = next(iter(zm.values())).size
        ts = np.arange(n_ticks, dtype=np.float64)
        pred = raw_predictions[sid]
        gts = pred.get("ground_truth", [])
        emits = pred.get("predictions", [])

        y = np.zeros(n_ticks, dtype=np.int8)
        for gt in gts:
            t_gt = float(gt.get("trigger_time_sec", 0.0))
            y[np.abs(ts - t_gt) <= 3.0] = 1

        # Subset excluding seconds whose only GT trigger was solved cleanly (TP_joint)
        y_fail = np.zeros(n_ticks, dtype=np.int8)
        keep_mask = np.ones(n_ticks, dtype=bool)
        for det in ev["gt_failure_details"]:
            win = np.abs(ts - float(det["t_gt"])) <= 3.0
            if det["status"] == "TP_joint":
                keep_mask[win] = False
            else:
                y_fail[win] = 1
        # Keep non-TP_joint GTs as 1 and quiet wait as 0 (mask out cleanly solved windows)
        keep_mask = keep_mask | (y_fail == 1)

        b = ev["autopsy_bucket"]
        strata_items[b].append((y, zm))
        if b in ("B1_visual_only", "B2_long_180s"):
            strata_items["B1_B2_visual"].append((y, zm))
        strata_items["overall_all"].append((y, zm))
        if np.any(keep_mask) and np.sum(y_fail[keep_mask] == 1) > 0:
            strata_items["onestreamer_failed_triggers"].append(
                (y_fail[keep_mask], {k: v[keep_mask] for k, v in zm.items()})
            )
            if b in ("B1_visual_only", "B2_long_180s"):
                strata_items["onestreamer_failed_visual_only"].append(
                    (y_fail[keep_mask], {k: v[keep_mask] for k, v in zm.items()})
                )

        # False-alarm vs GT vs Quiet Wait frame sets (exact timestamp t_emit clipped inside video)
        fp_mask = np.zeros(n_ticks, dtype=bool)
        for ei in ev["unmatched_emit_indices"]:
            ti = min(max(int(round(float(emits[ei]["t_sec"]))), 0), n_ticks - 1)
            if y[ti] == 0:
                fp_mask[ti] = True
        gt_mask = y == 1
        quiet_mask = (~gt_mask) & (~fp_mask)
        for sname in ("pix_diff", "aud_rms", "aud_flux", "vjepa_shift", "vjepa_surprise", "audio_jepa_shift"):
            arr = zm.get(sname)
            if arr is None:
                continue
            if np.any(gt_mask):
                fa_collect["true_gt_window"][sname].extend(arr[gt_mask].tolist())
            if np.any(fp_mask):
                fa_collect["onestreamer_false_alarm"][sname].extend(arr[fp_mask].tolist())
            if np.any(quiet_mask):
                fa_collect["quiet_wait"][sname].extend(arr[quiet_mask].tolist())

    microscope_auroc: dict[str, dict[str, Any]] = {}
    microscope_auprc: dict[str, dict[str, Any]] = {}
    for st_name, items in strata_items.items():
        microscope_auroc[st_name] = {}
        microscope_auprc[st_name] = {}
        for sname in sig_keys:
            delta_b = None
            if sname in ("vjepa_shift", "vjepa_surprise", "vjepa_surprise_l2"):
                delta_b = "pix_diff"
            elif sname == "audio_jepa_shift":
                delta_b = "aud_rms"
            sig_items = [
                (y, sig)
                for y, sig in items
                if sname in sig and (delta_b is None or delta_b in sig)
            ]
            if not sig_items:
                continue
            microscope_auroc[st_name][sname] = video_bootstrap_ci(
                sig_items, sname, exact_auroc, n_boot=n_boot, seed=0, delta_baseline=delta_b
            )
            microscope_auprc[st_name][sname] = video_bootstrap_ci(
                sig_items, sname, exact_auprc, n_boot=n_boot, seed=0, delta_baseline=delta_b
            )

    # Measurement 3: False-alarm vs GT vs Quiet distribution + pairwise separation
    false_alarm_sep: dict[str, Any] = {}
    for sname in ("vjepa_surprise", "vjepa_shift", "pix_diff", "audio_jepa_shift", "aud_rms"):
        gt_v = np.array(fa_collect["true_gt_window"][sname], dtype=np.float64)
        fp_v = np.array(fa_collect["onestreamer_false_alarm"][sname], dtype=np.float64)
        qw_v = np.array(fa_collect["quiet_wait"][sname], dtype=np.float64)
        sep_gt_fa = exact_auroc(
            np.concatenate([np.ones(gt_v.size), np.zeros(fp_v.size)]),
            np.concatenate([gt_v, fp_v]),
        ) if (gt_v.size > 0 and fp_v.size > 0) else None
        sep_fa_qw = exact_auroc(
            np.concatenate([np.ones(fp_v.size), np.zeros(qw_v.size)]),
            np.concatenate([fp_v, qw_v]),
        ) if (fp_v.size > 0 and qw_v.size > 0) else None
        false_alarm_sep[sname] = {
            "true_gt_window": _distribution_summary(gt_v),
            "onestreamer_false_alarm": _distribution_summary(fp_v),
            "quiet_wait": _distribution_summary(qw_v),
            "auroc_gt_vs_false_alarm": round(float(sep_gt_fa), 4) if sep_gt_fa is not None else None,
            "auroc_false_alarm_vs_quiet": round(float(sep_fa_qw), 4) if sep_fa_qw is not None else None,
        }

    # Measurement 4: 20 failure traces + 3 plots
    failure_cases = _select_20_failure_cases(evaluated, raw_predictions, phcm_traces, z_signals)

    metrics = {
        "n_evaluated_samples": len(evaluated),
        "onestreamer_by_bucket": by_bucket,
        "onestreamer_by_task": by_task,
        "onestreamer_by_horizon": by_horizon,
        "failure_taxonomy": {k: dict(v) for k, v in failure_taxonomy.items()},
        "phcm_stats": phcm_stats,
        "microscope_auroc": microscope_auroc,
        "microscope_auprc": microscope_auprc,
        "false_alarm_separation": false_alarm_sep,
        "per_sample_summary": [
            {k: v for k, v in ev.items() if k != "gt_failure_details"} for ev in evaluated
        ],
    }

    plot_files = _render_plots(out_dir, metrics, z_signals, raw_predictions, failure_cases)
    metrics["plot_files"] = plot_files

    with (out_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    with (out_dir / "failure_cases_20.json").open("w", encoding="utf-8") as f:
        json.dump(failure_cases, f, indent=2)
    _write_failure_cases_md(out_dir / "failure_cases_20.md", failure_cases)
    return metrics


def _summarize_phcm(
    samples: list[dict[str, Any]],
    evaluated: list[dict[str, Any]],
    phcm_traces: dict[str, dict[str, Any]],
    raw_predictions: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    obs_rates, sum_rates, sil_rates, final_toks = [], [], [], []
    tok_marks: dict[str, list[int]] = {m: [] for m in ("30", "60", "120", "180", "240", "300")}
    kw_cov_all, kw_cov_failed, kw_cov_tp = [0, 0], [0, 0], [0, 0]

    ev_by_id = {e["id"]: e for e in evaluated}
    for s in samples:
        tr = phcm_traces.get(s["video_id"])
        if not tr:
            continue
        obs_rates.append(float(tr.get("observe_per_min", 0.0)))
        sum_rates.append(float(tr.get("summary_per_min", 0.0)))
        sil_rates.append(float(tr.get("silence_per_min", 0.0)))
        final_toks.append(int(tr.get("final_tokens", 0)))
        for m in tok_marks:
            if m in tr.get("token_curve", {}):
                tok_marks[m].append(int(tr["token_curve"][m]))

        ev = ev_by_id.get(s["id"])
        cov_details = tr.get("gt_keyword_recall", {}).get("details", [])
        if ev and len(cov_details) == len(ev["gt_failure_details"]):
            for cd, fd in zip(cov_details, ev["gt_failure_details"]):
                if cd.get("covered") is None:
                    continue
                hit = 1 if cd["covered"] else 0
                kw_cov_all[0] += hit
                kw_cov_all[1] += 1
                if fd["status"] == "TP_joint":
                    kw_cov_tp[0] += hit
                    kw_cov_tp[1] += 1
                else:
                    kw_cov_failed[0] += hit
                    kw_cov_failed[1] += 1

    return {
        "n_videos": len(obs_rates),
        "mean_observe_per_min": round(float(np.mean(obs_rates)), 3) if obs_rates else None,
        "mean_summary_per_min": round(float(np.mean(sum_rates)), 3) if sum_rates else None,
        "mean_silence_per_min": round(float(np.mean(sil_rates)), 3) if sil_rates else None,
        "mean_final_tokens": round(float(np.mean(final_toks)), 1) if final_toks else None,
        "token_growth_curve": {
            m: {"n": len(vs), "mean_tokens": round(float(np.mean(vs)), 1)}
            for m, vs in tok_marks.items()
            if vs
        },
        "gt_keyword_in_phcm_all": {
            "covered": kw_cov_all[0],
            "total": kw_cov_all[1],
            "rate": round(kw_cov_all[0] / kw_cov_all[1], 4) if kw_cov_all[1] else None,
        },
        "gt_keyword_in_phcm_on_tp_joint": {
            "covered": kw_cov_tp[0],
            "total": kw_cov_tp[1],
            "rate": round(kw_cov_tp[0] / kw_cov_tp[1], 4) if kw_cov_tp[1] else None,
        },
        "gt_keyword_in_phcm_on_failed_gt": {
            "covered": kw_cov_failed[0],
            "total": kw_cov_failed[1],
            "rate": round(kw_cov_failed[0] / kw_cov_failed[1], 4) if kw_cov_failed[1] else None,
        },
    }


def _write_failure_cases_md(path: Path, cases: list[dict[str, Any]]) -> None:
    lines = ["# 20 Concrete Failure Case Traces — OneStreamer-4B + Predictive Microscope\n"]
    for idx, c in enumerate(cases, 1):
        z = c["z_at_t_gt"]
        zp = c["z_peak_win3s"]
        lines.append(
            f"## Case {idx}: `{c['sample_id']}` (`{c['autopsy_bucket']}` | `{c['task']}` | `{c['failure_mode']}`)\n"
            f"- **Video:** `{c['video_id']}` | **GT Trigger:** `{c['gt_trigger_sec']}s` (`{c.get('gt_trigger_type')}`)\n"
            f"- **Instruction Q:** {c['question']}\n"
            f"- **GT Response:** `{c['gt_response']}` ({c.get('gt_event_description') or ''})\n"
            f"- **OneStreamer-4B Output:** `{c['onestreamer_output']}` @ `{c['onestreamer_t_sec']}s`\n"
            f"- **Signal z @ t_GT (peak ±3s):** V-JEPA2.1 Surprise=`{z['vjepa_surprise']}` (`{zp['vjepa_surprise']}`), "
            f"V-JEPA2.1 Shift=`{z['vjepa_shift']}` (`{zp['vjepa_shift']}`), "
            f"Audio-JEPA Shift=`{z['audio_jepa_shift']}` (`{zp['audio_jepa_shift']}`), "
            f"pix_diff=`{z['pix_diff']}` (`{zp['pix_diff']}`), aud_rms=`{z['aud_rms']}` (`{zp['aud_rms']}`)\n"
            f"- **Last 3 PHCM Records Before `t_GT`:**\n"
        )
        if not c["last_3_phcm_before_t_gt"]:
            lines.append("  - *(none)*\n")
        else:
            for r in c["last_3_phcm_before_t_gt"]:
                lines.append(f"  - `[{r['kind']} {r['start']:.1f}-{r['end']:.1f}s]` {r['text']}\n")
        lines.append("\n")
    path.write_text("".join(lines), encoding="utf-8")
