"""Deterministic stratified slice selection and Cloud Build input staging."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .constants import (
    AUDIO_JEPA_HF_REPO,
    AUDIO_JEPA_HF_REV,
    BUCKET_SPECS,
    LOCAL_EXACT_TASKS,
    OMNIPRO_DATA_REPO,
    OMNIPRO_DATA_REV,
    ONESTREAMER_HF_REPO,
    ONESTREAMER_HF_REV,
    VJEPA2_CKPT_NAME,
    VJEPA2_CKPT_URL,
)


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            buf = f.read(chunk_size)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def _has_long_trigger(sample: dict[str, Any], min_sec: float = 180.0) -> bool:
    return any(
        float(gt.get("trigger_time_sec", 0.0)) >= min_sec
        for gt in sample.get("ground_truth", [])
    )


def _has_sound_trigger(sample: dict[str, Any]) -> bool:
    return any(
        gt.get("trigger_type") in ("visual+sound", "sound")
        for gt in sample.get("ground_truth", [])
    )


def _stratified_pick(
    candidates: list[dict[str, Any]],
    n_target: int,
    rng: random.Random,
    used_videos: set[str],
    preferred_tasks: list[str],
) -> list[dict[str, Any]]:
    """Deterministically pick n_target unique-video samples round-robin across tasks."""
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for s in candidates:
        if s["video_id"] in used_videos:
            continue
        by_task[s["task"]].append(s)

    for task in by_task:
        by_task[task].sort(key=lambda x: (str(x["video_id"]), str(x["id"])))
        rng.shuffle(by_task[task])

    selected: list[dict[str, Any]] = []
    # Deduplicate video_id per task first and pick one sample per video round-robin
    cursors = {t: 0 for t in preferred_tasks}
    while len(selected) < n_target:
        progressed = False
        for task in preferred_tasks:
            if len(selected) >= n_target:
                break
            pool = by_task.get(task, [])
            idx = cursors[task]
            while idx < len(pool) and pool[idx]["video_id"] in used_videos:
                idx += 1
            cursors[task] = idx
            if idx < len(pool):
                chosen = pool[idx]
                cursors[task] = idx + 1
                used_videos.add(chosen["video_id"])
                selected.append(chosen)
                progressed = True
        if not progressed:
            break

    if len(selected) < n_target:
        raise ValueError(
            f"Insufficient candidates: requested {n_target}, found {len(selected)}"
        )
    return selected


def select_stratified_slice(
    benchmark_records: list[dict[str, Any]],
    seed: int = 0,
    bucket_counts: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Select disjoint Buckets 1, 2, 3 strictly from the 7 local exact-match tasks."""
    counts = dict(BUCKET_SPECS)
    if bucket_counts:
        counts.update(bucket_counts)

    local = [s for s in benchmark_records if s.get("task") in LOCAL_EXACT_TASKS]
    rng = random.Random(seed)
    used_videos: set[str] = set()

    # 1. Select Bucket 2 first (rarest pool: audio_dependency == "none" & trigger >= 180s)
    b2_cands = [
        s
        for s in local
        if s.get("audio_dependency") == "none" and _has_long_trigger(s, 180.0)
    ]
    b2 = _stratified_pick(
        b2_cands, counts["B2_long_180s"], rng, used_videos, LOCAL_EXACT_TASKS
    )

    # 2. Select Bucket 1 (Visual-only fair test, audio_dependency == "none", disjoint)
    b1_cands = [s for s in local if s.get("audio_dependency") == "none"]
    b1 = _stratified_pick(
        b1_cands, counts["B1_visual_only"], rng, used_videos, LOCAL_EXACT_TASKS
    )

    # 3. Select Bucket 3 (Non-speech audio / cross-modal visual+sound & sound, disjoint)
    b3_cands = [s for s in local if _has_sound_trigger(s)]
    b3 = _stratified_pick(
        b3_cands, counts["B3_audio_sound"], rng, used_videos, LOCAL_EXACT_TASKS
    )

    all_entries: list[dict[str, Any]] = []
    for bucket_name, items in (
        ("B1_visual_only", b1),
        ("B2_long_180s", b2),
        ("B3_audio_sound", b3),
    ):
        for s in items:
            rec = dict(s)
            rec["autopsy_bucket"] = bucket_name
            all_entries.append(rec)

    task_counts = dict(Counter(e["task"] for e in all_entries))
    bucket_task_counts = {
        b: dict(Counter(e["task"] for e in all_entries if e["autopsy_bucket"] == b))
        for b in ("B1_visual_only", "B2_long_180s", "B3_audio_sound")
    }
    timeline_counts: dict[str, int] = {"0-60s": 0, "60-180s": 0, "180s+": 0}
    for e in all_entries:
        for gt in e.get("ground_truth", []):
            t_sec = float(gt.get("trigger_time_sec", 0.0))
            if t_sec < 60.0:
                timeline_counts["0-60s"] += 1
            elif t_sec < 180.0:
                timeline_counts["60-180s"] += 1
            else:
                timeline_counts["180s+"] += 1

    return {
        "seed": seed,
        "omnipro_data_repo": OMNIPRO_DATA_REPO,
        "omnipro_data_rev": OMNIPRO_DATA_REV,
        "local_tasks_only": list(LOCAL_EXACT_TASKS),
        "n_unique_videos": len(all_entries),
        "n_samples": len(all_entries),
        "bucket_counts": {b: counts[b] for b in ("B1_visual_only", "B2_long_180s", "B3_audio_sound")},
        "task_counts": task_counts,
        "bucket_task_counts": bucket_task_counts,
        "gt_timeline_counts": timeline_counts,
        "total_duration_sec": round(sum(float(e.get("duration", 0.0)) for e in all_entries), 2),
        "samples": all_entries,
    }


def _download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "python-omnipro-autopsy"})
    with urllib.request.urlopen(req, timeout=180) as r, tmp.open("wb") as f:
        while True:
            chunk = r.read(1024 * 1024)
            if not chunk:
                break
            f.write(chunk)
    os.replace(tmp, dest)


def stage_all_inputs(download_dir: Path, seed: int = 0) -> dict[str, Any]:
    """Download benchmark.json, 65 stratified videos, OneStreamer-4B, V-JEPA 2.1, Audio-JEPA."""
    from huggingface_hub import snapshot_download

    download_dir.mkdir(parents=True, exist_ok=True)
    bench_path = download_dir / "benchmark.json"
    if not bench_path.exists():
        bench_url = f"https://huggingface.co/datasets/{OMNIPRO_DATA_REPO}/resolve/{OMNIPRO_DATA_REV}/benchmark.json"
        print(f"[stage] Downloading benchmark.json from {bench_url}", flush=True)
        _download_file(bench_url, bench_path)

    with bench_path.open("r", encoding="utf-8") as f:
        benchmark_records = json.load(f)

    manifest = select_stratified_slice(benchmark_records, seed=seed)
    manifest["benchmark_json_sha256"] = sha256_file(bench_path)

    videos_dir = download_dir / "videos"
    videos_dir.mkdir(parents=True, exist_ok=True)
    total_video_bytes = 0
    for idx, sample in enumerate(manifest["samples"]):
        rel_path = str(sample["video_path"]).lstrip("/")
        local_video = videos_dir / Path(rel_path).name
        if not local_video.exists():
            encoded_rel = urllib.parse.quote(rel_path, safe="/")
            v_url = f"https://huggingface.co/datasets/{OMNIPRO_DATA_REPO}/resolve/{OMNIPRO_DATA_REV}/{encoded_rel}"
            print(f"[stage] [{idx+1}/{len(manifest['samples'])}] {local_video.name}", flush=True)
            _download_file(v_url, local_video)
        size_b = local_video.stat().st_size
        total_video_bytes += size_b
        sample["local_video_relpath"] = f"videos/{local_video.name}"
        sample["video_bytes"] = size_b
        sample["video_sha256"] = sha256_file(local_video)

    manifest["total_video_bytes"] = total_video_bytes
    manifest["total_video_gib"] = round(total_video_bytes / (1024 ** 3), 4)

    slice_manifest_path = download_dir / "slice_manifest.json"
    with slice_manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    # Download checkpoints
    print(f"[stage] Downloading {ONESTREAMER_HF_REPO}@{ONESTREAMER_HF_REV}", flush=True)
    onestreamer_dir = download_dir / "onestreamer-4b"
    snapshot_download(
        repo_id=ONESTREAMER_HF_REPO,
        revision=ONESTREAMER_HF_REV,
        local_dir=str(onestreamer_dir),
    )

    vjepa_path = download_dir / VJEPA2_CKPT_NAME
    if not vjepa_path.exists():
        print(f"[stage] Downloading {VJEPA2_CKPT_URL}", flush=True)
        _download_file(VJEPA2_CKPT_URL, vjepa_path)

    print(f"[stage] Downloading {AUDIO_JEPA_HF_REPO}@{AUDIO_JEPA_HF_REV}", flush=True)
    audio_jepa_dir = download_dir / "audio-jepa"
    snapshot_download(
        repo_id=AUDIO_JEPA_HF_REPO,
        revision=AUDIO_JEPA_HF_REV,
        local_dir=str(audio_jepa_dir),
    )

    inputs_manifest = {
        "slice_manifest_sha256": sha256_file(slice_manifest_path),
        "n_videos": manifest["n_unique_videos"],
        "total_video_gib": manifest["total_video_gib"],
        "vjepa_ckpt": VJEPA2_CKPT_NAME,
        "vjepa_ckpt_sha256": sha256_file(vjepa_path),
        "vjepa_ckpt_bytes": vjepa_path.stat().st_size,
        "audio_jepa_ckpt_sha256": sha256_file(audio_jepa_dir / "JEPA.ckpt"),
        "onestreamer_hf_repo": ONESTREAMER_HF_REPO,
        "onestreamer_hf_rev": ONESTREAMER_HF_REV,
        "onestreamer_files_sha256": {
            p.name: sha256_file(p)
            for p in sorted(onestreamer_dir.iterdir())
            if p.is_file()
        },
    }
    with (download_dir / "inputs_manifest.json").open("w", encoding="utf-8") as f:
        json.dump(inputs_manifest, f, indent=2)
    return inputs_manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--download-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    summary = stage_all_inputs(args.download_dir, seed=args.seed)
    print(json.dumps({k: v for k, v in summary.items() if k != "onestreamer_files_sha256"}, indent=2))


if __name__ == "__main__":
    main()
