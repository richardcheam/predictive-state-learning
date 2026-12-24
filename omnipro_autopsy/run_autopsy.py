"""Stage 1 runner: OneStreamer-4B (PHCM + OmniPro Online), V-JEPA 2.1, Audio-JEPA, scoring & receipts."""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

import torch

from .metrics_and_traces import run_scoring_and_export
from .microscope import run_microscope_pipeline
from .onestreamer_adapter import load_onestreamer_model, run_phcm_batch, run_proactive_batch
from .slice_select import sha256_file


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--onestreamer-root", type=str, default="/opt/onestreamer")
    parser.add_argument("--omnipro-root", type=str, default="/opt/omnipro")
    parser.add_argument("--vjepa2-root", type=str, default="/opt/vjepa2")
    parser.add_argument("--audio-jepa-root", type=str, default="/opt/audio_jepa")
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--min-pixels", type=int, default=3136)
    parser.add_argument("--max-pixels", type=int, default=50176)
    parser.add_argument("--soft-limit-min", type=float, default=75.0)
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--reuse-onestreamer-dir", type=Path, default=None)
    parser.add_argument("--reuse-audio-ckpt", type=Path, default=None)
    args = parser.parse_args()

    t_start = time.monotonic()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = args.out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    with (args.inputs_dir / "slice_manifest.json").open("r", encoding="utf-8") as f:
        slice_manifest = json.load(f)
    with (args.inputs_dir / "inputs_manifest.json").open("r", encoding="utf-8") as f:
        inputs_manifest = json.load(f)

    shutil.copy2(args.inputs_dir / "slice_manifest.json", args.out_dir / "slice_manifest.json")
    shutil.copy2(args.inputs_dir / "inputs_manifest.json", args.out_dir / "inputs_manifest.json")

    samples: list[dict[str, Any]] = slice_manifest["samples"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(
        f"[Autopsy] device={device} gpu={gpu_name} n_samples={len(samples)} "
        f"batch_size={args.batch_size} max_pixels={args.max_pixels} soft_limit_min={args.soft_limit_min}",
        flush=True,
    )

    # Reserve >= 20 min for Microscope + Scoring
    phcm_deadline = lambda: ((time.monotonic() - t_start) / 60.0) > max(args.soft_limit_min - 53.0, 20.0)
    proactive_deadline = lambda: ((time.monotonic() - t_start) / 60.0) > max(args.soft_limit_min - 20.0, 40.0)

    # Stage 1: OneStreamer-4B (PHCM + Proactive Online) — or reuse verified outputs from prior run
    t_s1 = time.monotonic()
    if (
        args.reuse_onestreamer_dir is not None
        and (args.reuse_onestreamer_dir / "phcm_traces.json").is_file()
        and (args.reuse_onestreamer_dir / "onestreamer_results.json").is_file()
    ):
        print(f"[Autopsy] Reusing verified Stage 1 outputs from {args.reuse_onestreamer_dir}", flush=True)
        with (args.reuse_onestreamer_dir / "phcm_traces.json").open("r", encoding="utf-8") as f:
            phcm_traces = json.load(f)
        with (args.reuse_onestreamer_dir / "onestreamer_results.json").open("r", encoding="utf-8") as f:
            proactive_results = json.load(f)
        shutil.copy2(args.reuse_onestreamer_dir / "phcm_traces.json", args.out_dir / "phcm_traces.json")
        shutil.copy2(args.reuse_onestreamer_dir / "onestreamer_results.json", args.out_dir / "onestreamer_results.json")
        print(
            f"[Autopsy] Reused PHCM={len(phcm_traces)}/{len(samples)}, "
            f"Proactive={len(proactive_results)}/{len(samples)}",
            flush=True,
        )
    else:
        model_path = str(args.inputs_dir / "onestreamer-4b")
        os_model, os_proc = load_onestreamer_model(
            model_path,
            device=device,
            min_pixels=args.min_pixels,
            max_pixels=args.max_pixels,
        )
        print(
            f"[Autopsy] Loaded OneStreamer-4B in {time.monotonic() - t_s1:.1f}s "
            f"alloc_vram={torch.cuda.memory_allocated() / (1024**3):.2f}GB"
            if torch.cuda.is_available() else f"[Autopsy] Loaded OneStreamer-4B on CPU",
            flush=True,
        )

        phcm_traces = run_phcm_batch(
            os_model,
            os_proc,
            samples,
            inputs_dir=args.inputs_dir,
            checkpoint_dir=ckpt_dir,
            onestreamer_root=args.onestreamer_root,
            batch_size=args.batch_size,
            min_pixels=args.min_pixels,
            max_pixels=args.max_pixels,
            soft_deadline_fn=phcm_deadline,
        )
        proactive_results = run_proactive_batch(
            os_model,
            os_proc,
            samples,
            phcm_traces=phcm_traces,
            inputs_dir=args.inputs_dir,
            checkpoint_dir=ckpt_dir,
            onestreamer_root=args.onestreamer_root,
            omnipro_root=args.omnipro_root,
            batch_size=args.batch_size,
            min_pixels=args.min_pixels,
            max_pixels=args.max_pixels,
            soft_deadline_fn=proactive_deadline,
        )

        with (args.out_dir / "phcm_traces.json").open("w", encoding="utf-8") as f:
            json.dump(phcm_traces, f)
        with (args.out_dir / "onestreamer_results.json").open("w", encoding="utf-8") as f:
            json.dump(proactive_results, f, indent=2)

        del os_model, os_proc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        print(
            f"[Autopsy] Stage 1 OneStreamer done in {(time.monotonic() - t_s1)/60.0:.2f} min "
            f"({len(proactive_results)}/{len(samples)} completed)",
            flush=True,
        )

    # Stages 2 + 3: Audio-JEPA + V-JEPA 2.1 + trivial deltas (run over evaluated samples)
    evaluated_samples = [s for s in samples if s["id"] in proactive_results]
    micro_deadline = (
        (lambda: ((time.monotonic() - t_start) / 60.0) > max(args.soft_limit_min - 2.0, 10.0))
        if args.reuse_onestreamer_dir is not None
        else None
    )
    signals = run_microscope_pipeline(
        evaluated_samples,
        inputs_dir=args.inputs_dir,
        out_dir=args.out_dir,
        vjepa2_root=args.vjepa2_root,
        audio_jepa_root=args.audio_jepa_root,
        device=device,
        checkpoint_every=8,
        soft_deadline_fn=micro_deadline,
        reuse_audio_ckpt=args.reuse_audio_ckpt,
    )

    # Stage 4: Scoring, CIs, 20 failure traces, and 3 diagnostic plots
    metrics = run_scoring_and_export(
        evaluated_samples,
        raw_predictions=proactive_results,
        phcm_traces=phcm_traces,
        signals=signals,
        out_dir=args.out_dir,
        n_boot=args.n_boot,
    )

    elapsed_min = (time.monotonic() - t_start) / 60.0
    artifacts = {}
    for p in sorted(args.out_dir.iterdir()):
        if p.is_file() and p.name not in ("receipt.json", "autopsy_receipt.json"):
            artifacts[p.name] = {
                "bytes": p.stat().st_size,
                "sha256": sha256_file(p),
            }

    receipt = {
        "status": "OK",
        "device": device,
        "gpu_name": gpu_name,
        "elapsed_min": round(elapsed_min, 3),
        "n_samples_target": len(samples),
        "n_samples_evaluated": len(evaluated_samples),
        "inputs_manifest_summary": {
            k: v for k, v in inputs_manifest.items() if k != "onestreamer_files_sha256"
        },
        "artifacts": artifacts,
        "headline_b1_b2_visual": metrics["onestreamer_by_bucket"].get("B1_B2_visual_primary"),
        "headline_b3_audio": metrics["onestreamer_by_bucket"].get("B3_audio_sound"),
    }
    with (args.out_dir / "autopsy_receipt.json").open("w", encoding="utf-8") as f:
        json.dump(receipt, f, indent=2)
    print(f"[Autopsy] COMPLETE in {elapsed_min:.2f} min. Receipt written cleanly.", flush=True)


if __name__ == "__main__":
    main()
