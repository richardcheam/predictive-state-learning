"""Stage 2 QC-FSV: Zero-training frozen OneStreamer-4B query-conditioned frame-time state verification."""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from .metrics_and_traces import _micro_metrics, evaluate_sample_exact, parse_streaming_output_local
from .offline_pregate import (
    MONOTONIC_COUNT_TASKS,
    _horizon_180_metrics,
    _paired_video_bootstrap,
    filter_f1_cooldown,
)
from .onestreamer_adapter import load_onestreamer_model

_REGIONS = (
    "top-left", "top-center", "top-right",
    "center-left", "center", "center-right",
    "bottom-left", "bottom-center", "bottom-right",
)


def decode_causal_window_3frames(video_path: str, t_sec: float) -> list[Image.Image]:
    """Decode strictly causal 3-frame window [max(0, t-2), max(0, t-1), t] as RGB PIL Images."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    max_idx = max(total_frames - 1, 0)
    times = [max(0.0, t_sec - 2.0), max(0.0, t_sec - 1.0), max(0.0, t_sec)]
    imgs: list[Image.Image] = []
    last_rgb = None
    for ts in times:
        fidx = min(max(int(round(ts * fps)), 0), max_idx)
        cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
        ok, bgr = cap.read()
        if ok and bgr is not None:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            last_rgb = rgb
            imgs.append(Image.fromarray(rgb))
        elif last_rgb is not None:
            imgs.append(Image.fromarray(last_rgb))
        else:
            imgs.append(Image.new("RGB", (224, 224), color=(0, 0, 0)))
    cap.release()
    return imgs


def serialize_bounded_ledger(state: dict[str, Any], max_tokens: int = 256) -> str:
    """Serialize typed state ledger with external timestamps, strictly bounded to <= max_tokens whitespace tokens."""
    compact = {
        "task_mode": state["task_mode"],
        "t_ext_sec": state["t_ext_sec"],
        "current_value": state["current_value"],
        "last_confirmed_t": state["last_confirmed_t"],
        "evidence_ledger": list(state["evidence_ledger"][-12:]),
    }
    txt = json.dumps(compact, separators=(",", ":"))
    while len(txt.split()) > max_tokens and compact["evidence_ledger"]:
        compact["evidence_ledger"].pop(0)
        txt = json.dumps(compact, separators=(",", ":"))
    return txt


def build_verification_prompt(task: str, question: str, t_sec: float, state: dict[str, Any]) -> str:
    """Build strictly causal query-conditioned frame-time verification prompt."""
    t_int = int(round(t_sec))
    t_lo = max(0, t_int - 2)
    ledger_json = serialize_bounded_ledger(state, max_tokens=200)

    if task in MONOTONIC_COUNT_TASKS:
        distinct_note = (
            "It must be a NEW, DISTINCT entity/setting not already in evidence_ledger."
            if task == "dedup_counting"
            else "It must be a NEW, completed target action occurring right now (not setup/idle motion or a continuation of the previous event)."
        )
        return (
            f"Live video verification at external timestamp t={t_int}s (3 frames from {t_lo}s to {t_int}s).\n"
            f"User task: {question}\n"
            f"Current verified state ledger: {ledger_json}\n"
            f"Inspect ONLY these 3 frames. Did a target event actually happen right now? {distinct_note}\n"
            f'Reply ONLY with strict JSON: {{"confirmed": true or false, "event": "3-6 word description"}}'
        )
    if task == "explicit_target_grounding":
        return (
            f"Live video verification at external timestamp t={t_int}s (3 frames from {t_lo}s to {t_int}s).\n"
            f"User task: {question}\n"
            f"Inspect ONLY these 3 frames. (1) Is the requested trigger condition happening right now? "
            f"(2) If yes, where is the REQUESTED TARGET OBJECT located in the frame? "
            f"Do NOT confuse a location mentioned in the trigger condition with the target object's actual location. "
            f"Choose ONE exact region: {', '.join(_REGIONS)}.\n"
            f'Reply ONLY with strict JSON: {{"confirmed": true or false, "position": "<region>"}}'
        )
    if task == "realtime_state_monitor":
        return (
            f"Live video verification at external timestamp t={t_int}s (3 frames from {t_lo}s to {t_int}s).\n"
            f"User task: {question}\n"
            f"Previous confirmed state: {state.get('current_value')}\n"
            f"Inspect ONLY these 3 frames. Did the monitored state actually transition to a new state right now?\n"
            f'Reply ONLY with strict JSON: {{"confirmed": true or false, "state": "<concise new state>"}}'
        )
    if task == "snapshot_counting":
        return (
            f"Live video verification at external timestamp t={t_int}s (3 frames from {t_lo}s to {t_int}s).\n"
            f"User task: {question}\n"
            f"Inspect ONLY these 3 frames. Is the requested scene/moment visible right now, and what is the exact integer count?\n"
            f'Reply ONLY with strict JSON: {{"confirmed": true or false, "count": <integer>}}'
        )
    return (
        f"Live video verification at external timestamp t={t_int}s (3 frames from {t_lo}s to {t_int}s).\n"
        f"User task: {question}\n"
        f"Current verified state ledger: {ledger_json}\n"
        f"Inspect ONLY these 3 frames. Is the requested event or condition actually occurring right now?\n"
        f'Reply ONLY with strict JSON: {{"confirmed": true or false, "response": "<one short sentence>"}}'
    )


def parse_verifier_json(raw_text: str, task: str) -> dict[str, Any]:
    """Parse strict JSON output from frozen OneStreamer-4B verifier with safe regex fallback."""
    txt = (raw_text or "").strip()
    m = re.search(r"\{.*\}", txt, flags=re.DOTALL)
    obj: dict[str, Any] = {}
    parse_ok = False
    if m:
        try:
            loaded = json.loads(m.group(0))
            if isinstance(loaded, dict):
                obj = loaded
                parse_ok = True
        except Exception:
            parse_ok = False

    if "confirmed" in obj:
        confirmed = bool(obj["confirmed"]) if isinstance(obj["confirmed"], bool) else str(obj["confirmed"]).lower() == "true"
    else:
        low = txt.lower()
        if re.search(r'"confirmed"\s*:\s*true|\bconfirmed\b.*true|^\s*yes\b', low):
            confirmed = True
        elif re.search(r'"confirmed"\s*:\s*false|\bconfirmed\b.*false|^\s*no\b', low):
            confirmed = False
        else:
            confirmed = False

    out: dict[str, Any] = {"confirmed": confirmed, "parse_ok": parse_ok, "raw_verifier": txt}
    if task in MONOTONIC_COUNT_TASKS:
        out["event"] = str(obj.get("event") or "verified_event")[:60]
    elif task == "explicit_target_grounding":
        pos_raw = str(obj.get("position") or txt).lower()
        found_pos = None
        for r in sorted(_REGIONS, key=len, reverse=True):
            if r in pos_raw:
                found_pos = r
                break
        out["position"] = found_pos
    elif task == "realtime_state_monitor":
        st = str(obj.get("state") or "").strip().strip("'\"")
        out["state"] = st if st else None
    elif task == "snapshot_counting":
        c_val = obj.get("count")
        if c_val is None:
            cm = re.search(r"-?\d+", txt)
            c_val = int(cm.group(0)) if cm else None
        else:
            try:
                c_val = int(c_val)
            except Exception:
                c_val = None
        out["count"] = c_val
    else:
        out["response"] = str(obj.get("response") or "").strip()
    return out


def apply_verifier_decision(
    task: str,
    t_sec: float,
    orig_emit: dict[str, Any],
    decision: dict[str, Any],
    state: dict[str, Any],
) -> dict[str, Any] | None:
    """Update typed state ledger S_{t-1} -> S_t causally and return verified emission or None (retracted)."""
    t_int = int(round(t_sec))
    state["t_ext_sec"] = t_int

    if not decision.get("confirmed", False):
        state["retraction_log"].append({"t_ext": t_int, "raw_emit": str(orig_emit.get("raw", ""))[:40]})
        if len(state["retraction_log"]) > 16:
            state["retraction_log"] = state["retraction_log"][-16:]
        return None

    new_emit = dict(orig_emit)
    if task in MONOTONIC_COUNT_TASKS:
        new_count = int(state["current_value"] or 0) + 1
        state["current_value"] = new_count
        state["last_confirmed_t"] = t_int
        state["evidence_ledger"].append({"t_ext": t_int, "event": decision.get("event", "event")})
        new_emit["raw"] = str(new_count)
        new_emit["parsed"] = parse_streaming_output_local(str(new_count), task)
    elif task == "explicit_target_grounding":
        pos = decision.get("position")
        if not pos:
            state["retraction_log"].append({"t_ext": t_int, "reason": "no_valid_position"})
            return None
        state["current_value"] = pos
        state["last_confirmed_t"] = t_int
        state["evidence_ledger"].append({"t_ext": t_int, "pos": pos})
        raw_out = f"Position: {pos}"
        new_emit["raw"] = raw_out
        new_emit["parsed"] = parse_streaming_output_local(raw_out, task)
    elif task == "realtime_state_monitor":
        st = decision.get("state")
        if not st:
            state["retraction_log"].append({"t_ext": t_int, "reason": "empty_state"})
            return None
        state["current_value"] = st.lower()
        state["last_confirmed_t"] = t_int
        state["evidence_ledger"].append({"t_ext": t_int, "state": st.lower()})
        new_emit["raw"] = st
        new_emit["parsed"] = parse_streaming_output_local(st, task)
    elif task == "snapshot_counting":
        cnt = decision.get("count")
        if cnt is None:
            state["retraction_log"].append({"t_ext": t_int, "reason": "no_count"})
            return None
        state["current_value"] = int(cnt)
        state["last_confirmed_t"] = t_int
        state["evidence_ledger"].append({"t_ext": t_int, "count": int(cnt)})
        new_emit["raw"] = str(int(cnt))
        new_emit["parsed"] = parse_streaming_output_local(str(int(cnt)), task)
    else:
        resp = decision.get("response") or str(orig_emit.get("raw", ""))
        state["current_value"] = "alerted"
        state["last_confirmed_t"] = t_int
        state["evidence_ledger"].append({"t_ext": t_int, "event": resp[:40]})
        new_emit["raw"] = resp
        new_emit["parsed"] = parse_streaming_output_local(resp, task)

    if len(state["evidence_ledger"]) > 16:
        state["evidence_ledger"] = state["evidence_ledger"][-16:]
    return new_emit


def check_early_stop_at_16(
    evals_qc: list[dict[str, Any]],
    evals_cd6s: list[dict[str, Any]],
    max_recall_drop: float = 0.10,
) -> tuple[bool, dict[str, float]]:
    """Return (should_abort, interim_stats) if QC-FSV Time R drops > 10 pp below F1_cd6s."""
    m_qc = _micro_metrics(evals_qc)
    m_base = _micro_metrics(evals_cd6s)
    drop = m_base["time_recall"] - m_qc["time_recall"]
    stats = {
        "n_videos": len(evals_qc),
        "qc_time_recall": round(m_qc["time_recall"], 4),
        "cd6s_time_recall": round(m_base["time_recall"], 4),
        "time_recall_drop": round(drop, 4),
        "qc_joint_f1": round(m_qc["joint_f1"], 4),
        "cd6s_joint_f1": round(m_base["joint_f1"], 4),
    }
    return (drop > max_recall_drop), stats


def verify_candidate_with_vlm(
    model,
    processor,
    frames: list[Image.Image],
    prompt: str,
    max_new_tokens: int = 64,
) -> tuple[str, float]:
    """Single greedy forward pass on frozen OneStreamer-4B over 3 causal frames."""
    import torch

    messages = [
        {
            "role": "user",
            "content": [{"type": "image", "image": im} for im in frames] + [{"type": "text", "text": prompt}],
        }
    ]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=frames, padding=True, return_tensors="pt").to(model.device)
    t0 = time.perf_counter()
    with torch.inference_mode():
        gen_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    lat_ms = (time.perf_counter() - t0) * 1000.0
    in_len = inputs["input_ids"].shape[1]
    out_txt = processor.batch_decode(gen_ids[:, in_len:], skip_special_tokens=True)[0].strip()
    return out_txt, lat_ms


def main() -> None:
    import torch

    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs-dir", type=Path, required=True)
    parser.add_argument("--reuse-results", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--max-pixels", type=int, default=100352)
    parser.add_argument("--soft-limit-min", type=float, default=22.0)
    parser.add_argument("--n-boot", type=int, default=2000)
    args = parser.parse_args()

    t_start = time.monotonic()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    slice_manifest = json.loads((args.inputs_dir / "slice_manifest.json").read_text(encoding="utf-8"))
    raw_results = json.loads(args.reuse_results.read_text(encoding="utf-8"))

    b12_samples = [
        s for s in slice_manifest["samples"]
        if s["id"] in raw_results and s["autopsy_bucket"] in ("B1_visual_only", "B2_long_180s")
    ]
    print(f"[QC-FSV] Loaded {len(b12_samples)} B1+B2 visual samples; loading frozen OneStreamer-4B...", flush=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, processor = load_onestreamer_model(
        str(args.inputs_dir / "onestreamer-4b"),
        device=device,
        max_pixels=args.max_pixels,
    )
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    print(f"[QC-FSV] Frozen OneStreamer-4B ready on {device} (0 added params, 0 training).", flush=True)

    qc_results: dict[str, dict[str, Any]] = {}
    cd6s_results: dict[str, dict[str, Any]] = {}
    evals_qc: list[dict[str, Any]] = []
    evals_cd6s: list[dict[str, Any]] = []
    latencies_ms: list[float] = []
    n_candidates_total = 0
    n_confirmed = 0
    n_retracted = 0
    n_parse_ok = 0
    early_stopped = False
    early_stop_stats: dict[str, Any] | None = None

    for idx, s in enumerate(b12_samples):
        if (time.monotonic() - t_start) / 60.0 > args.soft_limit_min:
            print(f"[QC-FSV] Soft limit reached at {idx}/{len(b12_samples)}; stopping cleanly.", flush=True)
            break

        sid = s["id"]
        task = s["task"]
        vpath = str(args.inputs_dir / s["local_video_relpath"])
        pred = dict(raw_results[sid])
        pred["autopsy_bucket"] = s["autopsy_bucket"]

        cd_emits = filter_f1_cooldown(list(pred.get("predictions", [])), 6.0)
        cd_mod = dict(pred)
        cd_mod["predictions"] = cd_emits
        cd6s_results[sid] = cd_mod
        evals_cd6s.append(evaluate_sample_exact(cd_mod, tolerance=3.0))

        state: dict[str, Any] = {
            "task_mode": task,
            "t_ext_sec": 0,
            "current_value": 0 if task in MONOTONIC_COUNT_TASKS else None,
            "last_confirmed_t": None,
            "evidence_ledger": [],
            "retraction_log": [],
        }
        verified_emits: list[dict[str, Any]] = []
        cand_logs: list[dict[str, Any]] = []

        for e in cd_emits:
            t_c = float(e["t_sec"])
            frames = decode_causal_window_3frames(vpath, t_c)
            prompt = build_verification_prompt(task, pred.get("question", ""), t_c, state)
            raw_v, lat_ms = verify_candidate_with_vlm(model, processor, frames, prompt, max_new_tokens=64)
            dec = parse_verifier_json(raw_v, task)
            latencies_ms.append(lat_ms)
            n_candidates_total += 1
            if dec["parse_ok"]:
                n_parse_ok += 1
            em = apply_verifier_decision(task, t_c, e, dec, state)
            if em is not None:
                verified_emits.append(em)
                n_confirmed += 1
            else:
                n_retracted += 1
            cand_logs.append({"t_sec": t_c, "orig_raw": e.get("raw"), "verifier": dec, "kept": em is not None, "lat_ms": round(lat_ms, 1)})

        qc_mod = dict(pred)
        qc_mod["predictions"] = verified_emits
        qc_mod["qc_fsv_state"] = state
        qc_mod["qc_fsv_trace"] = cand_logs
        qc_results[sid] = qc_mod
        evals_qc.append(evaluate_sample_exact(qc_mod, tolerance=3.0))

        done = idx + 1
        if done == 1 or done % 8 == 0 or done == len(b12_samples):
            vram_gb = torch.cuda.max_memory_allocated() / (1024**3) if torch.cuda.is_available() else 0.0
            print(
                f"[QC-FSV] [{done}/{len(b12_samples)}] {sid} cd6s={len(cd_emits)} -> kept={len(verified_emits)} "
                f"mean_lat={np.mean(latencies_ms):.1f}ms peak_vram={vram_gb:.2f}GB",
                flush=True,
            )
            ckpt_path = args.out_dir / f"ckpt_qc_fsv_{done:02d}.json"
            ckpt_path.write_text(json.dumps(qc_results, indent=2) + "\n", encoding="utf-8")
            print(f"[QC-FSV] Saved checkpoint {ckpt_path.name}", flush=True)

        if done == 16:
            should_abort, st16 = check_early_stop_at_16(evals_qc, evals_cd6s, max_recall_drop=0.10)
            early_stop_stats = st16
            print(f"[QC-FSV] 16-video early-stop check: {st16} -> abort={should_abort}", flush=True)
            if should_abort:
                early_stopped = True
                print("[QC-FSV] EARLY_STOP_TIME_R_COLLAPSE triggered (>10 pp Time R drop vs F1_cd6s).", flush=True)
                break

    # Final scoring & 2,000 paired video-bootstrap CIs vs F1_cd6s
    slices = {
        "B1_visual_only": lambda r: r["autopsy_bucket"] == "B1_visual_only",
        "B2_long_180s": lambda r: r["autopsy_bucket"] == "B2_long_180s",
        "B1_B2_visual": lambda r: r["autopsy_bucket"] in ("B1_visual_only", "B2_long_180s"),
        "B1_B2_counting": lambda r: (
            r["autopsy_bucket"] in ("B1_visual_only", "B2_long_180s") and r["task"] in MONOTONIC_COUNT_TASKS
        ),
    }
    metrics_by_slice: dict[str, Any] = {}
    for sl_name, fn in slices.items():
        r_qc = [r for r in evals_qc if fn(r)]
        r_cd = [r for r in evals_cd6s if fn(r)]
        if r_qc:
            metrics_by_slice[sl_name] = _paired_video_bootstrap(r_qc, r_cd, n_boot=args.n_boot, seed=0)

    h180_qc = _horizon_180_metrics(evals_qc, qc_results)
    h180_cd = _horizon_180_metrics(evals_cd6s, cd6s_results)

    b12 = metrics_by_slice["B1_B2_visual"]
    pass_jf1 = (b12["joint_f1"] > 0.156) and (b12["delta_joint_f1_ci"][0] > 0.0)
    pass_180 = h180_qc["tp_content"] > 2
    pass_tr = b12["time_recall"] >= 0.594
    verdict = "PASS" if (not early_stopped and pass_jf1 and pass_180 and pass_tr) else "KILL"

    vram_peak = torch.cuda.max_memory_allocated() / (1024**3) if torch.cuda.is_available() else 0.0
    summary = {
        "verdict": verdict,
        "early_stopped": early_stopped,
        "early_stop_16_stats": early_stop_stats,
        "n_videos_evaluated": len(evals_qc),
        "n_candidates_evaluated": n_candidates_total,
        "n_confirmed": n_confirmed,
        "n_retracted": n_retracted,
        "json_parse_ok_rate": round(n_parse_ok / max(n_candidates_total, 1), 4),
        "added_params": 0,
        "peak_vram_gb": round(vram_peak, 3),
        "mean_candidate_latency_ms": round(float(np.mean(latencies_ms)), 2) if latencies_ms else None,
        "p95_candidate_latency_ms": round(float(np.percentile(latencies_ms, 95)), 2) if latencies_ms else None,
        "elapsed_min": round((time.monotonic() - t_start) / 60.0, 3),
        "kill_bar_checks": {
            "pass_b12_joint_f1_gt_15_6_and_ci_pos": pass_jf1,
            "pass_180s_tp_content_gt_2": pass_180,
            "pass_b12_time_recall_ge_59_4": pass_tr,
        },
        "metrics_vs_f1_cd6s": metrics_by_slice,
        "horizon_180s_qc_fsv": h180_qc,
        "horizon_180s_f1_cd6s": h180_cd,
    }
    (args.out_dir / "qc_fsv_results.json").write_text(json.dumps(qc_results, indent=2) + "\n", encoding="utf-8")
    (args.out_dir / "qc_fsv_metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[QC-FSV] DONE verdict={verdict} elapsed={summary['elapsed_min']}m", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
