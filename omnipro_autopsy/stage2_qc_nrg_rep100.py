"""Stage 2 Powered Replication (N=100 disjoint B1+B2): OneStreamer-4B + F1_cd6s vs. hardened QC-NRG."""

from __future__ import annotations

import argparse
import gc
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from .metrics_and_traces import _micro_metrics, evaluate_sample_exact
from .offline_pregate import (
    MONOTONIC_COUNT_TASKS,
    _horizon_180_metrics,
    _paired_video_bootstrap,
    filter_f1_cooldown,
)
from .onestreamer_adapter import load_onestreamer_model, run_phcm_batch, run_proactive_batch
from .stage2_qc_fsv import decode_causal_window_3frames, verify_candidate_with_vlm
from .stage2_qc_nrg import (
    TIME_ONLY_TASKS,
    apply_nrg_update,
    build_nrg_prompt,
    parse_nrg_json,
)


def check_rep100_early_stop_at_50(
    evals_nrg: list[dict[str, Any]],
    evals_cd6s: list[dict[str, Any]],
) -> tuple[bool, dict[str, Any]]:
    """Pre-registered 50-video early-stop: abort if delta Joint F1 <= +1.0 pp OR delta tp_content <= 0."""
    m_nrg = _micro_metrics(evals_nrg)
    m_cd = _micro_metrics(evals_cd6s)
    d_jf1 = m_nrg["joint_f1"] - m_cd["joint_f1"]
    d_tpc = int(m_nrg["tp_content"] - m_cd["tp_content"])
    stats = {
        "n_videos": len(evals_nrg),
        "nrg_joint_f1": round(m_nrg["joint_f1"], 4),
        "cd6s_joint_f1": round(m_cd["joint_f1"], 4),
        "delta_joint_f1": round(d_jf1, 4),
        "nrg_tp_content": int(m_nrg["tp_content"]),
        "cd6s_tp_content": int(m_cd["tp_content"]),
        "delta_tp_content": d_tpc,
        "nrg_time_recall": round(m_nrg["time_recall"], 4),
        "cd6s_time_recall": round(m_cd["time_recall"], 4),
    }
    abort = (d_jf1 <= 0.01) or (d_tpc <= 0)
    return abort, stats


def build_strict_json_only_results(
    nrg_results: dict[str, dict[str, Any]],
    cd6s_results: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Ablation: revert any non-strict_json candidate back to F1_cd6s orig_raw to test strict_json-only pass."""
    out: dict[str, dict[str, Any]] = {}
    for sid, rec in nrg_results.items():
        mod = dict(rec)
        cd_emits = cd6s_results[sid]["predictions"]
        nrg_emits = rec["predictions"]
        trace = rec.get("qc_nrg_trace", [])
        strict_emits = []
        for idx, em in enumerate(nrg_emits):
            tr = trace[idx] if idx < len(trace) else {}
            if tr.get("vlm_called") and tr.get("regrounder", {}).get("parse_mode") != "strict_json":
                strict_emits.append(dict(cd_emits[idx]))
            else:
                strict_emits.append(dict(em))
        mod["predictions"] = strict_emits
        out[sid] = mod
    return out


def main() -> None:
    import torch

    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs-dir", type=Path, required=True, help="Dir with onestreamer-4b weights")
    parser.add_argument("--videos-dir", type=Path, required=True, help="Dir with slice_manifest_n100.json and videos/")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--resume-ckpt", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--proactive-max-pixels", type=int, default=50176)
    parser.add_argument("--nrg-max-pixels", type=int, default=100352)
    parser.add_argument("--block-size", type=int, default=10)
    parser.add_argument("--soft-limit-min", type=float, default=135.0)
    parser.add_argument("--n-boot", type=int, default=2000)
    args = parser.parse_args()

    t_start = time.monotonic()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads((args.videos_dir / "slice_manifest_n100.json").read_text(encoding="utf-8"))
    samples: list[dict[str, Any]] = manifest["samples"]
    print(f"[REP100] Loaded {len(samples)} disjoint B1+B2 samples; loading frozen OneStreamer-4B...", flush=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, processor = load_onestreamer_model(
        str(args.inputs_dir / "onestreamer-4b"),
        device=device,
        max_pixels=args.proactive_max_pixels,
    )
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    raw_results: dict[str, dict[str, Any]] = {}
    cd6s_results: dict[str, dict[str, Any]] = {}
    nrg_results: dict[str, dict[str, Any]] = {}
    phcm_traces: dict[str, dict[str, Any]] = {}
    latencies_ms: list[float] = []
    parse_modes: Counter[str] = Counter()
    n_candidates_total = 0
    n_vlm_calls = 0

    if args.resume_ckpt is not None and args.resume_ckpt.is_file():
        ck = json.loads(args.resume_ckpt.read_text(encoding="utf-8"))
        raw_results = ck.get("raw_results", {})
        cd6s_results = ck.get("cd6s_results", {})
        nrg_results = ck.get("nrg_results", {})
        phcm_traces = ck.get("phcm_traces", {})
        latencies_ms = ck.get("latencies_ms", [])
        parse_modes = Counter(ck.get("parse_modes", {}))
        n_candidates_total = int(ck.get("n_candidates_total", 0))
        n_vlm_calls = int(ck.get("n_vlm_calls", 0))
        print(f"[REP100] Resumed from {args.resume_ckpt.name}: {len(nrg_results)}/{len(samples)} done.", flush=True)

    early_stopped = False
    early_stop_50_stats: dict[str, Any] | None = None

    for b_start in range(0, len(samples), args.block_size):
        if (time.monotonic() - t_start) / 60.0 > args.soft_limit_min:
            print(f"[REP100] Soft limit reached at {len(nrg_results)}/{len(samples)}; stopping cleanly.", flush=True)
            break

        block = [s for s in samples[b_start : b_start + args.block_size] if s["id"] not in nrg_results]
        if not block:
            continue

        t_blk = time.monotonic()
        ckpt_dir = args.out_dir / "block_ckpts"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        # 1. PHCM + Proactive baseline for this 10-video block (at proactive_max_pixels=50176)
        processor.image_processor.max_pixels = args.proactive_max_pixels
        blk_phcm = run_phcm_batch(
            model,
            processor,
            block,
            inputs_dir=args.videos_dir,
            checkpoint_dir=ckpt_dir,
            batch_size=min(args.batch_size, len(block)),
            min_pixels=3136,
            max_pixels=args.proactive_max_pixels,
        )
        phcm_traces.update(blk_phcm)

        blk_raw = run_proactive_batch(
            model,
            processor,
            block,
            phcm_traces=phcm_traces,
            inputs_dir=args.videos_dir,
            checkpoint_dir=ckpt_dir,
            batch_size=min(args.batch_size, len(block)),
            min_pixels=3136,
            max_pixels=args.proactive_max_pixels,
        )
        raw_results.update(blk_raw)

        # 2. F1_cd6s + hardened QC-NRG re-grounding for this 10-video block (at nrg_max_pixels=100352)
        processor.image_processor.max_pixels = args.nrg_max_pixels
        for s in block:
            sid = s["id"]
            task = s["task"]
            vpath = str(args.videos_dir / s["local_video_relpath"])
            pred = dict(blk_raw[sid])
            pred["autopsy_bucket"] = s["autopsy_bucket"]

            cd_emits = filter_f1_cooldown(list(pred.get("predictions", [])), 6.0)
            cd_mod = dict(pred)
            cd_mod["predictions"] = cd_emits
            cd6s_results[sid] = cd_mod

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
                parse_modes[parsed_rg["parse_mode"]] += 1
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

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        done = len(nrg_results)
        vram_gb = torch.cuda.max_memory_allocated() / (1024**3) if torch.cuda.is_available() else 0.0
        print(
            f"[REP100] Block done: {done}/{len(samples)} videos "
            f"(block_wall={(time.monotonic()-t_blk)/60.0:.2f}m, total={(time.monotonic()-t_start)/60.0:.2f}m, "
            f"vlm_calls={n_vlm_calls}, strict_json={parse_modes['strict_json']}/{max(n_vlm_calls,1)}, peak_vram={vram_gb:.2f}GB)",
            flush=True,
        )

        ckpt_path = args.out_dir / f"ckpt_nrg_rep_{done:03d}.json"
        ckpt_path.write_text(
            json.dumps({
                "n_done": done,
                "raw_results": raw_results,
                "cd6s_results": cd6s_results,
                "nrg_results": nrg_results,
                "phcm_traces": phcm_traces,
                "latencies_ms": latencies_ms,
                "parse_modes": dict(parse_modes),
                "n_candidates_total": n_candidates_total,
                "n_vlm_calls": n_vlm_calls,
            }) + "\n",
            encoding="utf-8",
        )
        print(f"[REP100] Saved checkpoint {ckpt_path.name}", flush=True)

        if done == 50:
            ev_n50 = [evaluate_sample_exact(nrg_results[s["id"]], tolerance=3.0) for s in samples if s["id"] in nrg_results]
            ev_c50 = [evaluate_sample_exact(cd6s_results[s["id"]], tolerance=3.0) for s in samples if s["id"] in cd6s_results]
            should_abort, st50 = check_rep100_early_stop_at_50(ev_n50, ev_c50)
            early_stop_50_stats = st50
            print(f"[REP100] 50-video early-stop check: {st50} -> abort={should_abort}", flush=True)
            if should_abort:
                early_stopped = True
                print("[REP100] EARLY_STOP_AT_50 triggered (delta Joint F1 <= +1.0 pp or delta tp_content <= 0).", flush=True)
                break

    # Final scoring & 2,000 paired video-bootstrap CIs vs F1_cd6s
    done_samples = [s for s in samples if s["id"] in nrg_results]
    evals_nrg = [evaluate_sample_exact(nrg_results[s["id"]], tolerance=3.0) for s in done_samples]
    evals_cd6s = [evaluate_sample_exact(cd6s_results[s["id"]], tolerance=3.0) for s in done_samples]
    strict_only_results = build_strict_json_only_results(nrg_results, cd6s_results)
    evals_strict = [evaluate_sample_exact(strict_only_results[s["id"]], tolerance=3.0) for s in done_samples]

    slices = {
        "B1_visual_only": lambda r: r["autopsy_bucket"] == "B1_visual_only",
        "B2_long_180s": lambda r: r["autopsy_bucket"] == "B2_long_180s",
        "B1_B2_visual": lambda r: r["autopsy_bucket"] in ("B1_visual_only", "B2_long_180s"),
        "B1_B2_counting": lambda r: (
            r["autopsy_bucket"] in ("B1_visual_only", "B2_long_180s") and r["task"] in MONOTONIC_COUNT_TASKS
        ),
    }
    metrics_by_slice: dict[str, Any] = {}
    strict_by_slice: dict[str, Any] = {}
    for sl_name, fn in slices.items():
        r_nrg = [r for r in evals_nrg if fn(r)]
        r_cd = [r for r in evals_cd6s if fn(r)]
        r_st = [r for r in evals_strict if fn(r)]
        if r_nrg:
            metrics_by_slice[sl_name] = _paired_video_bootstrap(r_nrg, r_cd, n_boot=args.n_boot, seed=0)
            strict_by_slice[sl_name] = _paired_video_bootstrap(r_st, r_cd, n_boot=args.n_boot, seed=0)

    h180_nrg = _horizon_180_metrics(evals_nrg, nrg_results)
    h180_cd = _horizon_180_metrics(evals_cd6s, cd6s_results)
    h180_st = _horizon_180_metrics(evals_strict, strict_only_results)

    b12 = metrics_by_slice["B1_B2_visual"]
    b12_st = strict_by_slice["B1_B2_visual"]
    strict_rate = parse_modes["strict_json"] / max(n_vlm_calls, 1)

    pass_jf1 = (b12["delta_joint_f1"] >= 0.03) and (b12["delta_joint_f1_ci"][0] > 0.0)
    pass_strict_jf1 = (b12_st["delta_joint_f1"] >= 0.03) and (b12_st["delta_joint_f1_ci"][0] > 0.0)
    pass_180 = (h180_nrg["tp_content"] - h180_cd["tp_content"]) > 0
    pass_tr = abs(b12["delta_time_recall"]) < 1e-9
    pass_parse = strict_rate >= 0.90

    verdict = (
        "PASS"
        if (
            not early_stopped
            and len(done_samples) == len(samples)
            and pass_jf1
            and pass_strict_jf1
            and pass_180
            and pass_tr
            and pass_parse
        )
        else "KILL"
    )

    vram_peak = torch.cuda.max_memory_allocated() / (1024**3) if torch.cuda.is_available() else 0.0
    summary = {
        "verdict": verdict,
        "early_stopped": early_stopped,
        "early_stop_50_stats": early_stop_50_stats,
        "n_videos_evaluated": len(done_samples),
        "n_candidates_total": n_candidates_total,
        "n_vlm_calls": n_vlm_calls,
        "n_retracted": 0,
        "parse_modes": dict(parse_modes),
        "strict_json_rate": round(strict_rate, 4),
        "added_params": 0,
        "peak_vram_gb": round(vram_peak, 3),
        "mean_vlm_call_latency_ms": round(float(np.mean(latencies_ms)), 2) if latencies_ms else None,
        "p95_vlm_call_latency_ms": round(float(np.percentile(latencies_ms, 95)), 2) if latencies_ms else None,
        "elapsed_min": round((time.monotonic() - t_start) / 60.0, 3),
        "kill_bar_checks": {
            "pass_b12_delta_joint_f1_ge_3pp_and_ci_pos": pass_jf1,
            "pass_strict_json_only_holds": pass_strict_jf1,
            "pass_180s_delta_tp_content_gt_0": pass_180,
            "pass_delta_time_recall_eq_0": pass_tr,
            "pass_strict_json_rate_ge_90pct": pass_parse,
        },
        "metrics_vs_f1_cd6s": metrics_by_slice,
        "strict_json_only_vs_f1_cd6s": strict_by_slice,
        "horizon_180s_qc_nrg": h180_nrg,
        "horizon_180s_strict_json_only": h180_st,
        "horizon_180s_f1_cd6s": h180_cd,
    }
    (args.out_dir / "rep100_nrg_results.json").write_text(json.dumps(nrg_results, indent=2) + "\n", encoding="utf-8")
    (args.out_dir / "rep100_cd6s_results.json").write_text(json.dumps(cd6s_results, indent=2) + "\n", encoding="utf-8")
    (args.out_dir / "rep100_metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[REP100] DONE verdict={verdict} elapsed={summary['elapsed_min']}m", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
