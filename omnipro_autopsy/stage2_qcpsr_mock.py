"""Zero-GPU offline QC-PSR rule-based mock & headroom audit on recovered -04 OneStreamer-4B logs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .metrics_and_traces import evaluate_sample_exact
from .offline_pregate import (
    MONOTONIC_COUNT_TASKS,
    SEMANTIC_TASKS,
    _horizon_180_metrics,
    _paired_video_bootstrap,
    filter_f1_cooldown,
)


def _normalize_text(s: str) -> str:
    return " ".join((s or "").lower().strip().split())


def filter_qcpsr_mock_ledger(
    emits: list[dict[str, Any]],
    task: str,
    cooldown_sec: float = 6.0,
    confirm_hits: int = 1,
    confirm_window_sec: float = 4.0,
) -> list[dict[str, Any]]:
    """Stateless/rule-based QC-PSR mock (zero learned weights, strictly causal).

    Maintains a bounded typed state ledger (external timestamps, refractory cooldown,
    optional 2-hit confirmation/retraction, ledger-reindexed counts on counting tasks,
    and duplicate-text suppression on repeated identical semantic outputs).
    """
    ordered = sorted(emits, key=lambda x: float(x["t_sec"]))
    ledger: list[dict[str, Any]] = []
    pending: dict[str, Any] | None = None
    last_confirmed_t: float | None = None
    last_sem_norm: str | None = None
    out: list[dict[str, Any]] = []

    for e in ordered:
        t = float(e["t_sec"])
        raw = str(e.get("raw", ""))

        # Refractory floor against burst chatter
        if last_confirmed_t is not None and (t - last_confirmed_t) < cooldown_sec:
            continue

        # Optional 2-hit confirmation / retraction
        if confirm_hits >= 2:
            if pending is None or (t - pending["t_first"]) > confirm_window_sec:
                pending = {"t_first": t, "hits": 1, "raw": raw}
                continue
            pending["hits"] += 1
            if pending["hits"] < confirm_hits:
                continue
            pending = None

        # On semantic tasks, suppress verbatim-repeated state/grounding emissions
        if task in SEMANTIC_TASKS:
            norm = _normalize_text(raw)
            if last_sem_norm is not None and norm == last_sem_norm:
                continue
            last_sem_norm = norm

        ledger.append({"t_ext": t, "raw": raw})
        if len(ledger) > 16:
            ledger = ledger[-16:]
        last_confirmed_t = t

        ne = dict(e)
        if task in MONOTONIC_COUNT_TASKS:
            new_count = len(out) + 1
            ne["raw"] = str(new_count)
            ne["parsed"] = {"raw": str(new_count), "payload": str(new_count), "valid": True, "count": new_count}
        out.append(ne)

    return out


def filter_oracle_content_repair_on_cd6s(pred: dict[str, Any]) -> dict[str, Any]:
    """Diagnostic upper bound: hold F1_cd6s timestamps fixed, repair right_time_wrong_content emits."""
    mod = dict(pred)
    cd_emits = filter_f1_cooldown(list(pred.get("predictions", [])), 6.0)
    mod["predictions"] = cd_emits
    ev = evaluate_sample_exact(mod, tolerance=3.0)
    gts = pred.get("ground_truth", [])
    task = pred["task"]
    repaired = [dict(e) for e in cd_emits]
    for pm in ev["per_match"]:
        if not pm["content_ok"]:
            ei, gi = pm["emit_idx"], pm["gt_idx"]
            gt = gts[gi]
            if task in ("snapshot_counting", "cumulative_counting", "dedup_counting") and gt.get("count") is not None:
                c = int(gt["count"])
                repaired[ei]["raw"] = str(c)
                repaired[ei]["parsed"] = {"raw": str(c), "payload": str(c), "valid": True, "count": c}
            elif task == "explicit_target_grounding" and gt.get("position"):
                p = str(gt["position"])
                repaired[ei]["raw"] = f"Position: {p}"
                repaired[ei]["parsed"] = {"raw": f"Position: {p}", "payload": f"Position: {p}", "valid": True, "position": p}
            elif task == "realtime_state_monitor" and (gt.get("state_to") or gt.get("state")):
                st = str(gt.get("state_to") or gt.get("state"))
                repaired[ei]["raw"] = st
                repaired[ei]["parsed"] = {"raw": st, "payload": st, "valid": True, "state": st.lower()}
    mod["predictions"] = repaired
    return mod


def run_qcpsr_mock_dryrun(
    results_path: Path,
    slice_path: Path,
    out_json: Path,
    n_boot: int = 2000,
) -> dict[str, Any]:
    raw_results = json.loads(results_path.read_text(encoding="utf-8"))
    slice_manifest = json.loads(slice_path.read_text(encoding="utf-8"))
    samples = [s for s in slice_manifest["samples"] if s["id"] in raw_results]
    for s in samples:
        raw_results[s["id"]]["autopsy_bucket"] = s["autopsy_bucket"]

    policies = [
        "raw",
        "F1_cd6s",
        "QC_PSR_mock_ledger",
        "QC_PSR_mock_confirm2",
        "oracle_content_on_cd6s",
    ]
    eval_by_pol: dict[str, list[dict[str, Any]]] = {}
    preds_by_pol: dict[str, dict[str, dict[str, Any]]] = {}

    for pol in policies:
        evals: list[dict[str, Any]] = []
        pmap: dict[str, dict[str, Any]] = {}
        for s in samples:
            sid = s["id"]
            pred = raw_results[sid]
            task = pred["task"]
            if pol == "raw":
                mod = dict(pred)
            elif pol == "F1_cd6s":
                mod = dict(pred)
                mod["predictions"] = filter_f1_cooldown(list(pred.get("predictions", [])), 6.0)
            elif pol == "QC_PSR_mock_ledger":
                mod = dict(pred)
                mod["predictions"] = filter_qcpsr_mock_ledger(
                    list(pred.get("predictions", [])), task, cooldown_sec=6.0, confirm_hits=1
                )
            elif pol == "QC_PSR_mock_confirm2":
                mod = dict(pred)
                mod["predictions"] = filter_qcpsr_mock_ledger(
                    list(pred.get("predictions", [])), task, cooldown_sec=6.0, confirm_hits=2, confirm_window_sec=4.0
                )
            elif pol == "oracle_content_on_cd6s":
                mod = filter_oracle_content_repair_on_cd6s(pred)
            else:
                raise ValueError(pol)
            pmap[sid] = mod
            evals.append(evaluate_sample_exact(mod, tolerance=3.0))
        eval_by_pol[pol] = evals
        preds_by_pol[pol] = pmap

    slices = {
        "B1_visual_only": lambda r: r["autopsy_bucket"] == "B1_visual_only",
        "B2_long_180s": lambda r: r["autopsy_bucket"] == "B2_long_180s",
        "B1_B2_visual": lambda r: r["autopsy_bucket"] in ("B1_visual_only", "B2_long_180s"),
        "B1_B2_counting": lambda r: (
            r["autopsy_bucket"] in ("B1_visual_only", "B2_long_180s") and r["task"] in MONOTONIC_COUNT_TASKS
        ),
    }

    summary: dict[str, dict[str, Any]] = {}
    for pol in policies:
        summary[pol] = {}
        for sl_name, pred_fn in slices.items():
            cand_rows = [r for r in eval_by_pol[pol] if pred_fn(r)]
            base_rows = [r for r in eval_by_pol["F1_cd6s"] if pred_fn(r)]
            summary[pol][sl_name] = _paired_video_bootstrap(cand_rows, base_rows, n_boot=n_boot, seed=0)
        b12_rows = [r for r in eval_by_pol[pol] if r["autopsy_bucket"] in ("B1_visual_only", "B2_long_180s")]
        summary[pol]["B1_B2_horizon_180s"] = _horizon_180_metrics(b12_rows, preds_by_pol[pol])

    payload = {"n_boot": n_boot, "delta_reference": "F1_cd6s", "policies": summary}
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--slice-manifest", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--n-boot", type=int, default=2000)
    args = parser.parse_args()

    res = run_qcpsr_mock_dryrun(args.results, args.slice_manifest, args.out_json, n_boot=args.n_boot)
    for sl in ("B1_visual_only", "B2_long_180s", "B1_B2_visual", "B1_B2_counting"):
        print(f"\n=== {sl} (deltas vs F1_cd6s) ===")
        for pol, d in res["policies"].items():
            m = d[sl]
            print(
                f"  {pol:24s} | emits={m['num_emits']:3d} | "
                f"TimeR={m['time_recall']*100:5.1f}% (dR={m['delta_time_recall']*100:+5.1f}pp) | "
                f"TimeF1={m['time_f1']*100:5.1f}% | ContAcc={m['content_accuracy']*100:5.1f}% | "
                f"JointF1={m['joint_f1']*100:5.1f}% [{m['joint_f1_ci'][0]*100:4.1f},{m['joint_f1_ci'][1]*100:4.1f}] "
                f"(dJF1={m['delta_joint_f1']*100:+5.1f}pp [{m['delta_joint_f1_ci'][0]*100:+5.1f},{m['delta_joint_f1_ci'][1]*100:+5.1f}])"
            )
    print("\n=== B1+B2 HORIZON 180s+ ===")
    for pol, d in res["policies"].items():
        h = d["B1_B2_horizon_180s"]
        print(
            f"  {pol:24s} | emits={h['num_emits']:3d} gt={h['num_gt']:2d} | "
            f"tp_time={h['tp_time']:2d} tp_content={h['tp_content']:2d} | "
            f"TimeR={h['time_recall']*100:5.1f}% TimeF1={h['time_f1']*100:5.1f}% "
            f"ContAcc={h['content_accuracy']*100:5.1f}% JointF1={h['joint_f1']*100:5.1f}%"
        )


if __name__ == "__main__":
    main()
