"""Stage 2 QC-NRG: Zero-training non-retracting frame-time re-grounding + external-timestamp ledger."""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any

import numpy as np

from .metrics_and_traces import _micro_metrics, evaluate_sample_exact, parse_streaming_output_local
from .offline_pregate import (
    MONOTONIC_COUNT_TASKS,
    _horizon_180_metrics,
    _paired_video_bootstrap,
    filter_f1_cooldown,
)
from .onestreamer_adapter import load_onestreamer_model
from .stage2_qc_fsv import (
    _REGIONS,
    decode_causal_window_3frames,
    serialize_bounded_ledger,
    verify_candidate_with_vlm,
)

TIME_ONLY_TASKS = ("instant_event_alert", "semantic_condition_alert")


def build_nrg_prompt(task: str, question: str, t_sec: float, state: dict[str, Any]) -> str:
    """Build strictly causal non-retracting frame-time re-grounding prompt."""
    t_int = int(round(t_sec))
    t_lo = max(0, t_int - 2)
    ledger_json = serialize_bounded_ledger(state, max_tokens=200)

    if task in MONOTONIC_COUNT_TASKS:
        distinct_note = (
            "Answer true ONLY if this is a NEW, DISTINCT entity/setting not already in evidence_ledger."
            if task == "dedup_counting"
            else "Answer true ONLY if a NEW, completed target action occurs right now (not idle/setup motion or a continuation)."
        )
        return (
            f"Live video state update at external timestamp t={t_int}s (3 frames from {t_lo}s to {t_int}s).\n"
            f"User task: {question}\n"
            f"Current verified ledger: {ledger_json}\n"
            f"Inspect ONLY these 3 frames. Did a NEW target event occur right now? {distinct_note}\n"
            f'Output ONLY valid JSON with no prose. Example: {{"new_event": true, "event": "person enters kitchen"}}\n'
            f'Reply ONLY with strict JSON: {{"new_event": true or false, "event": "3-6 word description"}}'
        )
    if task == "explicit_target_grounding":
        return (
            f"Live video spatial grounding at external timestamp t={t_int}s (3 frames from {t_lo}s to {t_int}s).\n"
            f"User task: {question}\n"
            f"Inspect ONLY these 3 frames. Where is the REQUESTED TARGET OBJECT located in the frame? "
            f"Do NOT confuse any region mentioned in the trigger condition with the target object's actual location. "
            f"Choose ONE exact region: {', '.join(_REGIONS)}.\n"
            f'Output ONLY valid JSON with no prose. Example: {{"position": "center"}}\n'
            f'Reply ONLY with strict JSON: {{"position": "<region>"}}'
        )
    if task == "realtime_state_monitor":
        return (
            f"Live video state readout at external timestamp t={t_int}s (3 frames from {t_lo}s to {t_int}s).\n"
            f"User task: {question}\n"
            f"Previous state: {state.get('current_value')}\n"
            f"Inspect ONLY these 3 frames. What is the exact current monitored state right now (concise 1-4 words)?\n"
            f'Reply ONLY with strict JSON: {{"state": "<concise state>"}}'
        )
    if task == "snapshot_counting":
        return (
            f"Live video snapshot count at external timestamp t={t_int}s (3 frames from {t_lo}s to {t_int}s).\n"
            f"User task: {question}\n"
            f"Inspect ONLY these 3 frames. What is the exact integer count requested by the task right now?\n"
            f'Reply ONLY with strict JSON: {{"count": <integer>}}'
        )
    raise ValueError(f"Unexpected task for VLM prompt: {task}")


def parse_nrg_json(raw_text: str, task: str) -> dict[str, Any]:
    """Parse strict JSON from frozen OneStreamer-4B non-retracting re-grounder with hardened repair/fallback."""
    txt = (raw_text or "").strip()
    # Strip optional markdown code fences
    fence = re.search(r"```(?:json)?\s*(.*?)\s*```", txt, flags=re.DOTALL | re.IGNORECASE)
    cleaned = fence.group(1).strip() if fence else txt

    m = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    obj: dict[str, Any] = {}
    parse_ok = False
    parse_mode = "unparsed"
    if m:
        brace_txt = m.group(0)
        try:
            loaded = json.loads(brace_txt)
            if isinstance(loaded, dict):
                obj = loaded
                parse_ok = True
                parse_mode = "strict_json"
        except Exception:
            # Repair common malformed pattern: {"new_event": true, unquoted description...}
            rep = re.match(
                r'^\{\s*"(?:new_event|confirmed)"\s*:\s*(true|false)\s*,\s*(?:"event"\s*:\s*)?([^}"]+?)\s*\}$',
                brace_txt,
                flags=re.IGNORECASE | re.DOTALL,
            )
            if rep:
                obj = {
                    "new_event": rep.group(1).lower() == "true",
                    "event": rep.group(2).strip().strip("'\""),
                }
                parse_mode = "repaired_json"

    out: dict[str, Any] = {"parse_ok": parse_ok, "parse_mode": parse_mode, "raw_regrounder": txt}
    if task in MONOTONIC_COUNT_TASKS:
        if "new_event" in obj:
            ne = bool(obj["new_event"]) if isinstance(obj["new_event"], bool) else str(obj["new_event"]).lower() == "true"
        elif "confirmed" in obj:
            ne = bool(obj["confirmed"]) if isinstance(obj["confirmed"], bool) else str(obj["confirmed"]).lower() == "true"
        else:
            low = cleaned.lower()
            ne = bool(re.search(r'"new_event"\s*:\s*true|^\s*yes\b', low))
            if parse_mode == "unparsed" and re.search(r'"new_event"\s*:\s*(?:true|false)|\b(?:yes|no)\b', low):
                out["parse_mode"] = "prose_fallback"
        out["new_event"] = ne
        out["event"] = str(obj.get("event") or "verified_event")[:60]
    elif task == "explicit_target_grounding":
        pos_src = str(obj.get("position") or "").lower().strip()
        found_pos = None
        if pos_src:
            for r in sorted(_REGIONS, key=len, reverse=True):
                if re.search(rf"\b{re.escape(r)}\b", pos_src):
                    found_pos = r
                    break
        if found_pos is None:
            low = cleaned.lower()
            # Prefer explicit spatial-location prose phrasing before general scan
            loc_m = re.search(
                r"(?:located\s+in\s+the|in\s+the|position\s*:\s*)\s*(top-left|top-center|top-right|center-left|center-right|bottom-left|bottom-center|bottom-right|center)\b",
                low,
            )
            if loc_m:
                found_pos = loc_m.group(1)
            else:
                for r in sorted(_REGIONS, key=len, reverse=True):
                    if re.search(rf"\b{re.escape(r)}\b", low):
                        found_pos = r
                        break
            if found_pos is not None and not parse_ok:
                out["parse_mode"] = "prose_fallback"
        out["position"] = found_pos
    elif task == "realtime_state_monitor":
        st = str(obj.get("state") or "").strip().strip("'\"")
        out["state"] = st if st else None
    elif task == "snapshot_counting":
        c_val = obj.get("count")
        if c_val is None:
            cm = re.search(r"-?\d+", cleaned)
            c_val = int(cm.group(0)) if cm else None
            if c_val is not None and not parse_ok:
                out["parse_mode"] = "prose_fallback"
        else:
            try:
                c_val = int(c_val)
            except Exception:
                c_val = None
        out["count"] = c_val
    return out


def apply_nrg_update(
    task: str,
    t_sec: float,
    orig_emit: dict[str, Any],
    parsed_rg: dict[str, Any] | None,
    state: dict[str, Any],
) -> dict[str, Any]:
    """Non-retracting causal state update: ALWAYS returns an emission at t_sec (Δ Time R == 0.0 pp)."""
    t_int = int(round(t_sec))
    state["t_ext_sec"] = t_int
    new_emit = dict(orig_emit)

    if task in TIME_ONLY_TASKS or parsed_rg is None:
        return new_emit

    if task in MONOTONIC_COUNT_TASKS:
        if parsed_rg.get("new_event", False):
            state["current_value"] = int(state["current_value"] or 0) + 1
            state["last_confirmed_t"] = t_int
            state["evidence_ledger"].append({"t_ext": t_int, "event": parsed_rg.get("event", "event")})
        else:
            state["held_count_log"].append({"t_ext": t_int, "orig_raw": str(orig_emit.get("raw", ""))[:20]})
        emit_cnt = max(int(state["current_value"] or 0), 1)
        new_emit["raw"] = str(emit_cnt)
        new_emit["parsed"] = parse_streaming_output_local(str(emit_cnt), task)
    elif task == "explicit_target_grounding":
        pos = parsed_rg.get("position")
        if pos:
            state["current_value"] = pos
            state["last_confirmed_t"] = t_int
            state["evidence_ledger"].append({"t_ext": t_int, "pos": pos})
            raw_out = f"Position: {pos}"
            new_emit["raw"] = raw_out
            new_emit["parsed"] = parse_streaming_output_local(raw_out, task)
    elif task == "realtime_state_monitor":
        st = parsed_rg.get("state")
        if st:
            state["current_value"] = st.lower()
            state["last_confirmed_t"] = t_int
            state["evidence_ledger"].append({"t_ext": t_int, "state": st.lower()})
            new_emit["raw"] = st
            new_emit["parsed"] = parse_streaming_output_local(st, task)
    elif task == "snapshot_counting":
        cnt = parsed_rg.get("count")
        if cnt is not None:
            state["current_value"] = int(cnt)
            state["last_confirmed_t"] = t_int
            state["evidence_ledger"].append({"t_ext": t_int, "count": int(cnt)})
            new_emit["raw"] = str(int(cnt))
            new_emit["parsed"] = parse_streaming_output_local(str(int(cnt)), task)

    if len(state["evidence_ledger"]) > 16:
        state["evidence_ledger"] = state["evidence_ledger"][-16:]
    if len(state["held_count_log"]) > 16:
        state["held_count_log"] = state["held_count_log"][-16:]
    return new_emit


def check_nrg_early_stop_at_16(
    evals_nrg: list[dict[str, Any]],
    evals_cd6s: list[dict[str, Any]],
) -> tuple[bool, dict[str, Any]]:
    """Early-stop at 16/34 videos iff Δ tp_content <= 0 vs F1_cd6s (i.e. nrg_tp_content <= cd6s_tp_content)."""
    m_nrg = _micro_metrics(evals_nrg)
    m_cd = _micro_metrics(evals_cd6s)
    delta_tpc = int(m_nrg["tp_content"] - m_cd["tp_content"])
    stats = {
        "n_videos": len(evals_nrg),
        "nrg_tp_content": int(m_nrg["tp_content"]),
        "cd6s_tp_content": int(m_cd["tp_content"]),
        "delta_tp_content": delta_tpc,
        "nrg_joint_f1": round(m_nrg["joint_f1"], 4),
        "cd6s_joint_f1": round(m_cd["joint_f1"], 4),
        "nrg_time_recall": round(m_nrg["time_recall"], 4),
        "cd6s_time_recall": round(m_cd["time_recall"], 4),
    }
    return (delta_tpc <= 0), stats


def main() -> None:
    import torch

    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs-dir", type=Path, required=True)
    parser.add_argument("--reuse-results", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--max-pixels", type=int, default=100352)
    parser.add_argument("--soft-limit-min", type=float, default=16.0)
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
    print(f"[QC-NRG] Loaded {len(b12_samples)} B1+B2 visual samples; loading frozen OneStreamer-4B...", flush=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, processor = load_onestreamer_model(
        str(args.inputs_dir / "onestreamer-4b"),
        device=device,
        max_pixels=args.max_pixels,
    )
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    print(f"[QC-NRG] Frozen OneStreamer-4B ready on {device} (0 added params, 0 training, 0 retractions).", flush=True)

    nrg_results: dict[str, dict[str, Any]] = {}
    cd6s_results: dict[str, dict[str, Any]] = {}
    evals_nrg: list[dict[str, Any]] = []
    evals_cd6s: list[dict[str, Any]] = []
    latencies_ms: list[float] = []
    n_candidates_total = 0
    n_vlm_calls = 0
    n_parse_ok = 0
    early_stopped = False
    early_stop_stats: dict[str, Any] | None = None

    for idx, s in enumerate(b12_samples):
        if (time.monotonic() - t_start) / 60.0 > args.soft_limit_min:
            print(f"[QC-NRG] Soft limit reached at {idx}/{len(b12_samples)}; stopping cleanly.", flush=True)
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
            "held_count_log": [],
        }
        updated_emits: list[dict[str, Any]] = []
        cand_logs: list[dict[str, Any]] = []

        for e in cd_emits:
            t_c = float(e["t_sec"])
            n_candidates_total += 1
            if task in TIME_ONLY_TASKS:
                em = apply_nrg_update(task, t_c, e, None, state)
                updated_emits.append(em)
                cand_logs.append({"t_sec": t_c, "orig_raw": e.get("raw"), "new_raw": em.get("raw"), "vlm_called": False})
                continue

            frames = decode_causal_window_3frames(vpath, t_c)
            prompt = build_nrg_prompt(task, pred.get("question", ""), t_c, state)
            raw_v, lat_ms = verify_candidate_with_vlm(model, processor, frames, prompt, max_new_tokens=48)
            parsed_rg = parse_nrg_json(raw_v, task)
            latencies_ms.append(lat_ms)
            n_vlm_calls += 1
            if parsed_rg["parse_ok"]:
                n_parse_ok += 1
            em = apply_nrg_update(task, t_c, e, parsed_rg, state)
            updated_emits.append(em)
            cand_logs.append({
                "t_sec": t_c,
                "orig_raw": e.get("raw"),
                "new_raw": em.get("raw"),
                "regrounder": parsed_rg,
                "vlm_called": True,
                "lat_ms": round(lat_ms, 1),
            })

        assert len(updated_emits) == len(cd_emits), "Non-retracting invariant violated!"
        nrg_mod = dict(pred)
        nrg_mod["predictions"] = updated_emits
        nrg_mod["qc_nrg_state"] = state
        nrg_mod["qc_nrg_trace"] = cand_logs
        nrg_results[sid] = nrg_mod
        evals_nrg.append(evaluate_sample_exact(nrg_mod, tolerance=3.0))

        done = idx + 1
        if done == 1 or done % 8 == 0 or done == len(b12_samples):
            vram_gb = torch.cuda.max_memory_allocated() / (1024**3) if torch.cuda.is_available() else 0.0
            mlat = float(np.mean(latencies_ms)) if latencies_ms else 0.0
            print(
                f"[QC-NRG] [{done}/{len(b12_samples)}] {sid} emits={len(updated_emits)} "
                f"vlm_calls={n_vlm_calls} mean_lat={mlat:.1f}ms peak_vram={vram_gb:.2f}GB",
                flush=True,
            )
            ckpt_path = args.out_dir / f"ckpt_qc_nrg_{done:02d}.json"
            ckpt_path.write_text(json.dumps(nrg_results, indent=2) + "\n", encoding="utf-8")
            print(f"[QC-NRG] Saved checkpoint {ckpt_path.name}", flush=True)

        if done == 16:
            should_abort, st16 = check_nrg_early_stop_at_16(evals_nrg, evals_cd6s)
            early_stop_stats = st16
            print(f"[QC-NRG] 16-video early-stop check: {st16} -> abort={should_abort}", flush=True)
            if should_abort:
                early_stopped = True
                print("[QC-NRG] EARLY_STOP_NO_CONTENT_GAIN triggered (delta tp_content <= 0 vs F1_cd6s).", flush=True)
                break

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
        r_nrg = [r for r in evals_nrg if fn(r)]
        r_cd = [r for r in evals_cd6s if fn(r)]
        if r_nrg:
            metrics_by_slice[sl_name] = _paired_video_bootstrap(r_nrg, r_cd, n_boot=args.n_boot, seed=0)

    h180_nrg = _horizon_180_metrics(evals_nrg, nrg_results)
    h180_cd = _horizon_180_metrics(evals_cd6s, cd6s_results)

    b12 = metrics_by_slice["B1_B2_visual"]
    pass_jf1 = (b12["joint_f1"] > 0.156) and (b12["delta_joint_f1_ci"][0] > 0.0)
    pass_180 = h180_nrg["tp_content"] > 2
    pass_tr = b12["time_recall"] >= 0.594
    verdict = "PASS" if (not early_stopped and len(evals_nrg) == len(b12_samples) and pass_jf1 and pass_180 and pass_tr) else "KILL"

    vram_peak = torch.cuda.max_memory_allocated() / (1024**3) if torch.cuda.is_available() else 0.0
    summary = {
        "verdict": verdict,
        "early_stopped": early_stopped,
        "early_stop_16_stats": early_stop_stats,
        "n_videos_evaluated": len(evals_nrg),
        "n_candidates_total": n_candidates_total,
        "n_vlm_calls": n_vlm_calls,
        "n_retracted": 0,
        "json_parse_ok_rate": round(n_parse_ok / max(n_vlm_calls, 1), 4),
        "added_params": 0,
        "peak_vram_gb": round(vram_peak, 3),
        "mean_vlm_call_latency_ms": round(float(np.mean(latencies_ms)), 2) if latencies_ms else None,
        "p95_vlm_call_latency_ms": round(float(np.percentile(latencies_ms, 95)), 2) if latencies_ms else None,
        "elapsed_min": round((time.monotonic() - t_start) / 60.0, 3),
        "kill_bar_checks": {
            "pass_b12_joint_f1_gt_15_6_and_ci_pos": pass_jf1,
            "pass_180s_tp_content_gt_2": pass_180,
            "pass_b12_time_recall_ge_59_4": pass_tr,
        },
        "metrics_vs_f1_cd6s": metrics_by_slice,
        "horizon_180s_qc_nrg": h180_nrg,
        "horizon_180s_f1_cd6s": h180_cd,
    }
    (args.out_dir / "qc_nrg_results.json").write_text(json.dumps(nrg_results, indent=2) + "\n", encoding="utf-8")
    (args.out_dir / "qc_nrg_metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[QC-NRG] DONE verdict={verdict} elapsed={summary['elapsed_min']}m", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
