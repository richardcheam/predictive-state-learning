"""OneStreamer-4B (PHCM + StreamingSession) adapter for OmniPro true-online evaluation."""

from __future__ import annotations

import gc
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import cv2
import numpy as np
from PIL import Image

from .constants import ONESTREAMER_CODE_REV


def _ensure_sys_paths(onestreamer_root: str = "/opt/onestreamer", omnipro_root: str = "/opt/omnipro") -> None:
    p_one = str(Path(onestreamer_root) / "Eval" / "Proactive_Eval" / "OneStreamer" / "src")
    p_shared = str(Path(onestreamer_root) / "Eval" / "Proactive_Eval")
    p_omni = str(Path(omnipro_root))
    for p in (p_one, p_shared, p_omni):
        if p not in sys.path:
            sys.path.insert(0, p)


PROACTIVE_BRIDGE_NOTE = (
    "Follow the task instructions and response grammar below. "
    "When answering a trigger, start with </Response> followed immediately by the exact required output format (and do not repeat prior answers). "
    "Otherwise emit </Silence> or </Standby> alone.\n\n"
)


def parse_proactive_tag(raw: str) -> tuple[str, str]:
    """Extract (tag_kind, payload_for_omnipro) from raw OneStreamer proactive output."""
    text = (raw or "").strip()
    if not text:
        return "empty", ""
    if text.startswith("</Silence>"):
        return "silence", ""
    if text.startswith("</Standby>"):
        return "standby", ""
    if text.startswith("</Response>"):
        payload = text[len("</Response>") :].lstrip(" \t:\n")
        return "response", payload
    return "untagged", text


def compute_phcm_keyword_recall(
    phcm_events: list[dict[str, Any]],
    gts: list[dict[str, Any]],
    window_pre_sec: float = 10.0,
    window_post_sec: float = 3.0,
) -> dict[str, Any]:
    """Check whether key content tokens from GT description/response appear in PHCM text around t_GT."""
    stop = {
        "the", "a", "an", "in", "on", "at", "to", "of", "and", "or", "is", "are",
        "was", "were", "has", "have", "that", "this", "it", "with", "for", "from",
        "by", "as", "into", "now", "when", "just", "event", "occurs", "state",
    }
    covered = 0
    total = 0
    details = []
    for gt in gts:
        t_gt = float(gt.get("trigger_time_sec", 0.0))
        gt_txt = " ".join(
            str(gt.get(k, "") or "")
            for k in ("event_description", "response", "state_to")
        ).lower()
        tokens = [w.strip(".,!?:;\"'()[]{}") for w in gt_txt.split()]
        kw = [w for w in tokens if len(w) >= 4 and w not in stop]
        if not kw:
            details.append({"t_gt": t_gt, "covered": None, "keywords": []})
            continue
        total += 1
        nearby_txt = " ".join(
            str(ev.get("text", "")).lower()
            for ev in phcm_events
            if float(ev.get("end", 0.0)) >= (t_gt - window_pre_sec)
            and float(ev.get("start", 0.0)) <= (t_gt + window_post_sec)
        )
        hits = [w for w in set(kw) if w in nearby_txt]
        is_cov = len(hits) >= 1
        if is_cov:
            covered += 1
        details.append({"t_gt": t_gt, "covered": is_cov, "hits": hits, "keywords": sorted(set(kw))})
    return {
        "covered_gts": covered,
        "scorable_gts": total,
        "rate": (covered / total) if total > 0 else None,
        "details": details,
    }


def load_onestreamer_model(
    model_path: str,
    device: str = "cuda",
    dtype_str: str = "bfloat16",
    attn_implementation: str = "sdpa",
    min_pixels: int = 3136,
    max_pixels: int = 100352,
):
    """Load MCG-NJU/OneStreamer-4B once in bf16 + SDPA."""
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    processor = AutoProcessor.from_pretrained(
        model_path,
        min_pixels=min_pixels,
        max_pixels=max_pixels,
        local_files_only=True,
    )
    processor.tokenizer.padding_side = "left"
    dtype = getattr(torch, dtype_str) if isinstance(dtype_str, str) else dtype_str
    model = AutoModelForImageTextToText.from_pretrained(
        model_path,
        dtype=dtype,
        attn_implementation=attn_implementation,
        device_map=device,
        local_files_only=True,
    )
    model.eval()
    return model, processor


def _strip_end_tokens(text: str) -> str:
    for tok in ("<|im_end|>", "<|endoftext|>"):
        text = text.replace(tok, "")
    return text.strip()


def _extract_frames_at_timestamps(video_path: str, timestamps_sec: list[float]) -> list[Image.Image]:
    """Decode sequential frames at requested float timestamps using cv2."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if fps <= 0.0 or total_frames <= 0:
        cap.release()
        raise ValueError(f"Invalid fps/frames for {video_path}: fps={fps}, total={total_frames}")

    targets = [min(max(int(round(t * fps)), 0), total_frames - 1) for t in timestamps_sec]
    unique_sorted = sorted(set(targets))
    cache: dict[int, Image.Image] = {}

    cur = 0
    ptr = 0
    n_u = len(unique_sorted)
    while ptr < n_u:
        target_idx = unique_sorted[ptr]
        if target_idx - cur > 90:
            cap.set(cv2.CAP_PROP_POS_FRAMES, target_idx)
            cur = target_idx
        while cur < target_idx:
            if not cap.grab():
                break
            cur += 1
        ret, bgr = cap.read()
        if not ret:
            break
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb)
        while ptr < n_u and unique_sorted[ptr] == cur:
            cache[unique_sorted[ptr]] = img
            ptr += 1
        cur += 1
    cap.release()

    if not cache:
        raise RuntimeError(f"Decoded zero frames from {video_path}")
    last_img = next(iter(cache.values()))
    out = []
    for idx in targets:
        if idx in cache:
            last_img = cache[idx]
        out.append(last_img)
    return out


def _presize_frames_once(frames: list[Image.Image], processor, min_pixels: int, max_pixels: int) -> list[Image.Image]:
    """Resize unique PIL frames once to aligned smart_resize dimensions to eliminate per-tick CPU overhead."""
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize

    if not frames:
        return frames
    ip = processor.image_processor
    factor = int(getattr(ip, "patch_size", 16)) * int(getattr(ip, "merge_size", 2))
    w0, h0 = frames[0].size
    new_h, new_w = smart_resize(h0, w0, factor=factor, min_pixels=min_pixels, max_pixels=max_pixels)
    if (new_w, new_h) == (w0, h0):
        return frames
    memo: dict[int, Image.Image] = {}
    out = []
    for fr in frames:
        fid = id(fr)
        if fid not in memo:
            memo[fid] = fr.resize((new_w, new_h), Image.Resampling.BICUBIC)
        out.append(memo[fid])
    return out


def _cast_inputs_to_model(inputs: dict[str, Any], model) -> dict[str, Any]:
    """Move batch dict to model device and cast vision tensors to model.dtype (e.g., bf16)."""
    device = model.device
    model_dtype = getattr(model, "dtype", None)
    out: dict[str, Any] = {}
    for k, v in inputs.items():
        if hasattr(v, "to"):
            vt = v.to(device)
            if model_dtype is not None and k in ("pixel_values", "pixel_values_videos"):
                vt = vt.to(model_dtype)
            out[k] = vt
        else:
            out[k] = v
    return out


def _build_proactive_chat(
    system_prompt: str,
    mem_text: str,
    session_prompt: str,
    emits_history: list[dict[str, Any]],
    window_turns: list[tuple[int, Image.Image, Optional[str]]],
) -> list[dict[str, Any]]:
    """Build multi-turn StreamingSession chat with causal PHCM memory and sliding visual turns."""
    chat: list[dict[str, Any]] = [
        {"role": "system", "content": [{"type": "text", "text": system_prompt}]}
    ]
    for i, (t_idx, fr, raw_ans) in enumerate(window_turns):
        user_content: list[dict[str, Any]] = []
        if i == 0:
            if mem_text:
                user_content.append({"type": "text", "text": mem_text + "\n\n"})
            user_content.append({"type": "text", "text": PROACTIVE_BRIDGE_NOTE + session_prompt + "\n"})
            if emits_history:
                h_str = "\n".join(
                    f"  [{h['t_sec']:.0f}s] {h['raw']}" for h in emits_history[-8:]
                )
                user_content.append({"type": "text", "text": f"Previous emits:\n{h_str}\n"})
        user_content.append({"type": "text", "text": f"<{t_idx}s-{t_idx + 1}s>"})
        user_content.append({"type": "image", "image": fr})
        chat.append({"role": "user", "content": user_content})
        if raw_ans is not None:
            chat.append({"role": "assistant", "content": [{"type": "text", "text": raw_ans}]})
    return chat


class OneStreamerStreaming:
    """OmniPro StreamingModel wrapper around MCG-NJU/OneStreamer-4B (PHCM + StreamingSession)."""

    accepts_audio: bool = False
    native_fps: float = 1.0

    def __init__(
        self,
        model_path: str,
        onestreamer_root: str = "/opt/onestreamer",
        omnipro_root: str = "/opt/omnipro",
        max_rounds: int = 6,
        phcm_max_tokens: int = 768,
        min_pixels: int = 3136,
        max_pixels: int = 100352,
    ) -> None:
        _ensure_sys_paths(onestreamer_root, omnipro_root)
        self.model_path = model_path
        self.model, self.processor = load_onestreamer_model(
            model_path,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
        )
        self.max_rounds = max_rounds
        self.phcm_max_tokens = phcm_max_tokens
        self.instruction = ""
        self.task_meta: dict[str, Any] = {}
        self.phcm_events: list[dict[str, Any]] = []
        self._window_turns: list[tuple[int, Image.Image, Optional[str]]] = []

    def name(self) -> str:
        return "OneStreamer-4B"

    def set_phcm_events(self, events: list[dict[str, Any]]) -> None:
        self.phcm_events = events

    def begin(self, instruction: str, task_meta: Dict[str, Any]) -> None:
        self.instruction = instruction
        self.task_meta = dict(task_meta)
        self._window_turns = []

    def observe(
        self,
        frame,
        t_sec: float,
        history: List[Dict[str, Any]],
        audio_chunk: Optional[np.ndarray] = None,
    ) -> Optional[str]:
        import torch
        from onestreamer.memory import MemoryBank, MemoryEvent
        from shared import inference_fast as online

        img = frame if isinstance(frame, Image.Image) else Image.fromarray(frame)
        t_i = int(round(t_sec))
        self._window_turns.append((t_i, img, None))
        if len(self._window_turns) > self.max_rounds:
            self._window_turns = self._window_turns[-self.max_rounds :]

        # Build causal PHCM memory strictly up to t_sec
        causal_ev = [
            MemoryEvent.from_dict(ev)
            for ev in self.phcm_events
            if float(ev["end"]) <= float(t_sec) + 1e-6
        ]
        bank = MemoryBank(causal_ev)
        mem_text, _ = bank.render_with_budget(
            "hierarchical",
            self.task_meta.get("question", ""),
            self.processor.tokenizer,
            self.phcm_max_tokens,
        )
        chat = _build_proactive_chat(
            online.SYSTEM, mem_text, self.instruction, history, self._window_turns
        )
        inputs = _cast_inputs_to_model(
            self.processor.apply_chat_template(
                chat,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
            ),
            self.model,
        )

        tok = self.processor.tokenizer
        with torch.inference_mode():
            out = self.model.generate(
                **inputs,
                max_new_tokens=48,
                do_sample=False,
                temperature=1.0,
                top_p=1.0,
                top_k=0,
                use_cache=True,
                pad_token_id=tok.pad_token_id or tok.eos_token_id,
            )
        gen_ids = out[:, inputs["input_ids"].shape[-1] :]
        raw = _strip_end_tokens(tok.batch_decode(gen_ids, skip_special_tokens=False)[0])
        prev_t, prev_img, _ = self._window_turns[-1]
        self._window_turns[-1] = (prev_t, prev_img, raw)
        kind, payload = parse_proactive_tag(raw)
        if kind in ("silence", "standby", "empty"):
            return None
        return payload if payload else None

    def end(self) -> None:
        self._window_turns = []


def _two_stage_control_generate(
    model,
    processor,
    items: list[Any],
    build_inputs_fn,
    max_new_tokens: int,
) -> list[str]:
    """Run 1-token control gate over full batch, then generate() only for non-silent items."""
    import torch

    tok = processor.tokenizer
    tok.padding_side = "left"
    silence_id = tok.convert_tokens_to_ids("</Silence>")
    standby_id = tok.convert_tokens_to_ids("</Standby>")
    eos_id = tok.eos_token_id
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else eos_id

    stop_map: dict[int, str] = {}
    if isinstance(silence_id, int) and silence_id >= 0:
        stop_map[silence_id] = "</Silence>"
    if isinstance(standby_id, int) and standby_id >= 0:
        stop_map[standby_id] = "</Standby>"
    if isinstance(eos_id, int) and eos_id >= 0 and eos_id not in stop_map:
        stop_map[eos_id] = ""

    inputs = build_inputs_fn(items)
    prompt_len_all = inputs["input_ids"].shape[-1]
    with torch.inference_mode():
        probe_out = model.generate(
            **inputs,
            max_new_tokens=1,
            do_sample=False,
            temperature=1.0,
            top_p=1.0,
            top_k=0,
            use_cache=False,
            pad_token_id=pad_id,
        )
    first_ids = probe_out[:, prompt_len_all].tolist()

    out_texts = [""] * len(items)
    active_idxs: list[int] = []
    for i, fid in enumerate(first_ids):
        if fid in stop_map:
            out_texts[i] = stop_map[fid]
        else:
            active_idxs.append(i)

    if active_idxs:
        sub_inputs = (
            inputs
            if len(active_idxs) == len(items)
            else build_inputs_fn([items[i] for i in active_idxs])
        )
        with torch.inference_mode():
            gen_out = model.generate(
                **sub_inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=1.0,
                top_p=1.0,
                top_k=0,
                use_cache=True,
                pad_token_id=pad_id,
            )
        sub_prompt_len = sub_inputs["input_ids"].shape[-1]
        texts = tok.batch_decode(gen_out[:, sub_prompt_len:], skip_special_tokens=False)
        for pos, i in enumerate(active_idxs):
            out_texts[i] = _strip_end_tokens(texts[pos])

    return out_texts


def _batched_generate_chat(
    model,
    processor,
    chats: list[list[dict[str, Any]]],
    max_new_tokens: int,
) -> list[str]:
    """Run left-padded two-stage batched Qwen3-VL generation for chat messages."""

    def _build(sub_chats):
        processor.tokenizer.padding_side = "left"
        return _cast_inputs_to_model(
            processor.apply_chat_template(
                sub_chats,
                add_generation_prompt=True,
                tokenize=True,
                padding=True,
                return_dict=True,
                return_tensors="pt",
            ),
            model,
        )

    return _two_stage_control_generate(model, processor, chats, _build, max_new_tokens=max_new_tokens)


def _encode_phcm_update_turn(
    processor,
    frames: list[Image.Image],
    timestamps: list[float],
    turn_start: float,
    turn_end: float,
    min_pixels: int = 3136,
    max_pixels: int = 100352,
) -> dict[str, Any]:
    """Exact VideoCaptionSession.encode equivalent producing clean tensors + visual tag."""
    import torch
    import torchvision.transforms.functional as TF
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize

    fr_list = list(frames)
    ts_list = list(timestamps)
    temporal = int(processor.video_processor.temporal_patch_size)
    while len(fr_list) % temporal:
        fr_list.append(fr_list[-1])
        ts_list.append(ts_list[-1])

    vt = torch.stack([torch.from_numpy(np.array(f)).permute(2, 0, 1) for f in fr_list])
    ip = processor.image_processor
    factor = int(ip.patch_size) * int(ip.merge_size)
    h, w = smart_resize(
        vt.shape[-2], vt.shape[-1], factor=factor, min_pixels=min_pixels, max_pixels=max_pixels
    )
    vt = TF.resize(vt, [h, w], interpolation=TF.InterpolationMode.BICUBIC)
    vp = processor.video_processor(
        videos=[vt], do_sample_frames=False, do_resize=False, return_tensors="pt"
    )
    grid = vp["video_grid_thw"][0]
    merge = int(processor.video_processor.merge_size)
    tokens_per_block = int(grid[1] * grid[2]) // (merge * merge)
    block = "<|vision_start|>" + "<|video_pad|>" * tokens_per_block + "<|vision_end|>"
    visual = "".join(
        f"<{sum(ts_list[i:i+temporal])/temporal:.1f} seconds>" + block
        for i in range(0, len(ts_list), temporal)
    )
    visual += f"<{turn_start:.1f}-{turn_end:.1f} seconds>"
    return {
        "visual": visual,
        "pixel_values_videos": vp["pixel_values_videos"],
        "video_grid_thw": vp["video_grid_thw"],
        "start": turn_start,
        "end": turn_end,
        "answer": None,
    }


def _batched_phcm_generate(model, processor, sessions_turns: list[list[dict[str, Any]]], protocol, max_new_tokens: int) -> list[str]:
    import torch

    tok = processor.tokenizer
    tok.padding_side = "left"
    prompts = []
    pv_list = []
    grid_list = []
    for history in sessions_turns:
        chat = [{"role": "system", "content": protocol.system}]
        for i, turn in enumerate(history):
            text = (
                protocol.instruction.replace("<VIDEO_CONTEXT>", turn["visual"])
                if i == 0
                else turn["visual"]
            )
            chat.append({"role": "user", "content": text})
            if turn["answer"] is not None:
                chat.append({"role": "assistant", "content": turn["answer"]})
        prompts.append(tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True))
        for t in history:
            pv_list.append(t["pixel_values_videos"])
            grid_list.append(t["video_grid_thw"])
    inputs = tok(prompts, padding=True, return_tensors="pt")
    inputs["pixel_values_videos"] = torch.cat(pv_list, dim=0)
    inputs["video_grid_thw"] = torch.cat(grid_list, dim=0)
    inputs = _cast_inputs_to_model(inputs, model)

    with torch.inference_mode():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=1.0,
            top_p=1.0,
            top_k=0,
            use_cache=True,
            pad_token_id=tok.pad_token_id or tok.eos_token_id,
        )
    prompt_len = inputs["input_ids"].shape[-1]
    texts = tok.batch_decode(out[:, prompt_len:], skip_special_tokens=False)
    return [_strip_end_tokens(t) for t in texts]


def run_phcm_batch(
    model,
    processor,
    samples: list[dict[str, Any]],
    inputs_dir: Path,
    checkpoint_dir: Path,
    onestreamer_root: str = "/opt/onestreamer",
    batch_size: int = 12,
    max_rounds: int = 3,
    update_sec: float = 6.0,
    min_pixels: int = 3136,
    max_pixels: int = 50176,
    soft_deadline_fn: Optional[Callable[[], bool]] = None,
) -> dict[str, dict[str, Any]]:
    """Run question-agnostic PHCM caption memory construction across all samples."""
    _ensure_sys_paths(onestreamer_root)
    import torch
    from onestreamer.caption_optimized import SegmentScopeTracker
    from onestreamer.memory import MemoryBank, MemoryEvent
    from onestreamer.prompts import get_caption_control_protocol, validate_caption_control_tokens

    protocol = get_caption_control_protocol()
    validate_caption_control_tokens(processor.tokenizer, protocol)

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    phcm_cache_path = checkpoint_dir / "phcm_traces.json"
    results: dict[str, dict[str, Any]] = {}
    if phcm_cache_path.exists():
        with phcm_cache_path.open("r", encoding="utf-8") as f:
            results = json.load(f)

    todo = sorted(
        [s for s in samples if s["video_id"] not in results],
        key=lambda x: float(x.get("duration", 0.0)),
    )
    print(f"[PHCM] {len(results)} cached, {len(todo)} remaining (batch_size={batch_size}, max_rounds={max_rounds})", flush=True)

    for b_start in range(0, len(todo), batch_size):
        if soft_deadline_fn and soft_deadline_fn():
            print("[PHCM] Soft deadline reached; stopping cleanly.", flush=True)
            break
        batch = todo[b_start : b_start + batch_size]
        t_b0 = time.perf_counter()

        # Pre-extract 2-fps timestamps grouped by update_sec=2.0s windows
        states = []
        max_steps = 0
        for s in batch:
            vpath = str(inputs_dir / s["local_video_relpath"])
            dur = float(s.get("duration", 0.0))
            n_upd = max(1, int(math.ceil(dur / update_sec)))
            ts_all: list[float] = []
            win_meta: list[tuple[float, float, int, int]] = []
            for k in range(n_upd):
                a = k * update_sec
                b = min((k + 1) * update_sec, dur if dur > a else a + 0.5)
                # 1 temporal patch block (n_fr=2 frames) per update_sec window
                n_fr = 2
                ts_k = np.linspace(a, max(a, b - 0.1), n_fr).tolist()
                i0 = len(ts_all)
                ts_all.extend(ts_k)
                win_meta.append((a, b, i0, len(ts_all)))
            frames_all = _extract_frames_at_timestamps(vpath, ts_all)
            states.append(
                {
                    "sample": s,
                    "frames_all": frames_all,
                    "ts_all": ts_all,
                    "win_meta": win_meta,
                    "history": [],
                    "tracker": SegmentScopeTracker(fallback_start=0.0, control_protocol=protocol.name),
                    "events": [],
                    "raw_counts": Counter(),
                    "tok_curve": {},
                }
            )
            max_steps = max(max_steps, len(win_meta))

        tok = processor.tokenizer
        for step_idx in range(max_steps):
            active = [st for st in states if step_idx < len(st["win_meta"])]
            if not active:
                break
            for st in active:
                a, b, i0, i1 = st["win_meta"][step_idx]
                turn = _encode_phcm_update_turn(
                    processor,
                    st["frames_all"][i0:i1],
                    st["ts_all"][i0:i1],
                    a,
                    b,
                    min_pixels=min_pixels,
                    max_pixels=max_pixels,
                )
                st["history"].append(turn)
                st["history"] = st["history"][-max_rounds:]

            raws = _batched_phcm_generate(
                model,
                processor,
                [st["history"] for st in active],
                protocol,
                max_new_tokens=36,
            )
            for st, raw in zip(active, raws):
                st["history"][-1]["answer"] = raw
                a, b, _, _ = st["win_meta"][step_idx]
                ev = st["tracker"].parse_online(raw, a, b)
                st["raw_counts"][ev.kind] += 1
                if ev.kind in ("response", "summary") and ev.text:
                    st["events"].append(ev.to_dict())
                # Record token count checkpoints at multiples of 30s (or final step)
                t_b = int(round(b))
                for mark in (30, 60, 120, 180, 240, 300):
                    if str(mark) not in st["tok_curve"] and b >= mark:
                        bank = MemoryBank([MemoryEvent.from_dict(x) for x in st["events"]])
                        rendered = bank.render("hierarchical")
                        st["tok_curve"][str(mark)] = len(tok.encode(rendered, add_special_tokens=False)) if rendered else 0

        for st in states:
            vid = st["sample"]["video_id"]
            bank = MemoryBank([MemoryEvent.from_dict(x) for x in st["events"]])
            rendered = bank.render("hierarchical")
            final_tok = len(tok.encode(rendered, add_special_tokens=False)) if rendered else 0
            dur = float(st["sample"].get("duration", 0.0))
            n_min = max(dur / 60.0, 1e-6)
            kw_cov = compute_phcm_keyword_recall(st["events"], st["sample"].get("ground_truth", []))
            results[vid] = {
                "video_id": vid,
                "sample_id": st["sample"]["id"],
                "duration": dur,
                "counts": dict(st["raw_counts"]),
                "observe_per_min": st["raw_counts"].get("response", 0) / n_min,
                "summary_per_min": st["raw_counts"].get("summary", 0) / n_min,
                "silence_per_min": st["raw_counts"].get("standby", 0) / n_min,
                "final_tokens": final_tok,
                "token_curve": st["tok_curve"],
                "gt_keyword_recall": kw_cov,
                "events": st["events"],
            }
            # Free PIL image references immediately
            st["frames_all"].clear()
            st["history"].clear()

        with phcm_cache_path.open("w", encoding="utf-8") as f:
            json.dump(results, f)

        dt = time.perf_counter() - t_b0
        vram_gb = (
            torch.cuda.max_memory_allocated() / (1024 ** 3)
            if torch.cuda.is_available()
            else 0.0
        )
        print(
            f"[PHCM] Batch {b_start//batch_size + 1} done ({len(results)}/{len(samples)} videos) "
            f"wall={dt:.1f}s max_steps={max_steps} peak_vram={vram_gb:.2f}GB "
            f"({dt/max(max_steps,1)*1000:.0f}ms/step)",
            flush=True,
        )

    return results


def run_proactive_batch(
    model,
    processor,
    samples: list[dict[str, Any]],
    phcm_traces: dict[str, dict[str, Any]],
    inputs_dir: Path,
    checkpoint_dir: Path,
    onestreamer_root: str = "/opt/onestreamer",
    omnipro_root: str = "/opt/omnipro",
    batch_size: int = 12,
    max_rounds: int = 2,
    phcm_max_tokens: int = 768,
    min_pixels: int = 3136,
    max_pixels: int = 50176,
    soft_deadline_fn: Optional[Callable[[], bool]] = None,
) -> dict[str, dict[str, Any]]:
    """Run OmniPro 1-fps proactive streaming evaluation across all samples in batches."""
    _ensure_sys_paths(onestreamer_root, omnipro_root)
    import torch
    from onestreamer.memory import MemoryBank, MemoryEvent
    from shared import inference_fast as online
    from utils.online_parser import parse_streaming_output
    from utils.prompts import build_online_session_prompt

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    proactive_path = checkpoint_dir / "onestreamer_results.json"
    results: dict[str, dict[str, Any]] = {}
    if proactive_path.exists():
        with proactive_path.open("r", encoding="utf-8") as f:
            results = json.load(f)

    todo = sorted(
        [s for s in samples if s["id"] not in results],
        key=lambda x: float(x.get("duration", 0.0)),
    )
    print(f"[Proactive] {len(results)} cached, {len(todo)} remaining (batch_size={batch_size}, max_rounds={max_rounds})", flush=True)

    for b_start in range(0, len(todo), batch_size):
        if soft_deadline_fn and soft_deadline_fn():
            print("[Proactive] Soft deadline reached; stopping cleanly.", flush=True)
            break
        batch = todo[b_start : b_start + batch_size]
        t_b0 = time.perf_counter()

        states = []
        max_ticks = 0
        for s in batch:
            vpath = str(inputs_dir / s["local_video_relpath"])
            dur = float(s.get("duration", 0.0))
            t_end = int(round(dur))
            ts_list = [float(t) for t in range(0, t_end + 1)]
            frames = _presize_frames_once(
                _extract_frames_at_timestamps(vpath, ts_list),
                processor,
                min_pixels=min_pixels,
                max_pixels=max_pixels,
            )
            prompt = build_online_session_prompt(s["task"], s)
            phcm_ev = phcm_traces.get(s["video_id"], {}).get("events", [])
            states.append(
                {
                    "sample": s,
                    "frames": frames,
                    "prompt": prompt,
                    "phcm_events": phcm_ev,
                    "window_turns": [],
                    "emits": [],
                    "tag_counts": Counter(),
                    "max_tick": t_end,
                }
            )
            max_ticks = max(max_ticks, t_end + 1)

        tok = processor.tokenizer
        for tick in range(max_ticks):
            active = [st for st in states if tick <= st["max_tick"]]
            if not active:
                break
            chats = []
            for st in active:
                s = st["sample"]
                st["window_turns"].append((tick, st["frames"][tick], None))
                if len(st["window_turns"]) > max_rounds:
                    st["window_turns"] = st["window_turns"][-max_rounds:]
                causal_ev = [
                    MemoryEvent.from_dict(ev)
                    for ev in st["phcm_events"]
                    if float(ev["end"]) <= float(tick) + 1e-6
                ]
                bank = MemoryBank(causal_ev)
                mem_text, _ = bank.render_with_budget(
                    "hierarchical", s.get("question", ""), tok, phcm_max_tokens
                )
                chats.append(
                    _build_proactive_chat(
                        online.SYSTEM,
                        mem_text,
                        st["prompt"],
                        st["emits"],
                        st["window_turns"],
                    )
                )

            raws = _batched_generate_chat(model, processor, chats, max_new_tokens=24)
            for st, raw in zip(active, raws):
                prev_t, prev_fr, _ = st["window_turns"][-1]
                st["window_turns"][-1] = (prev_t, prev_fr, raw)
                tag_kind, payload = parse_proactive_tag(raw)
                st["tag_counts"][tag_kind] += 1
                if tag_kind not in ("silence", "standby", "empty") and payload:
                    s_task = st["sample"]["task"]
                    parsed = parse_streaming_output(payload, s_task)
                    keep = {k: parsed[k] for k in ("position", "count", "state", "valid") if k in parsed}
                    st["emits"].append(
                        {
                            "t_sec": float(tick),
                            "raw": payload,
                            "raw_full": raw,
                            "tag_kind": tag_kind,
                            "parsed": keep,
                        }
                    )

        for st in states:
            s = st["sample"]
            results[s["id"]] = {
                "id": s["id"],
                "video_id": s["video_id"],
                "task": s["task"],
                "autopsy_bucket": s["autopsy_bucket"],
                "duration": float(s.get("duration", 0.0)),
                "question": s.get("question", ""),
                "audio_dependency": s.get("audio_dependency"),
                "ground_truth": s.get("ground_truth", []),
                "predictions": st["emits"],
                "tag_counts": dict(st["tag_counts"]),
                "model": "OneStreamer-4B",
                "eval_mode": "online",
                "eval_config": {
                    "fps": 1.0,
                    "max_rounds": max_rounds,
                    "phcm_max_tokens": phcm_max_tokens,
                    "min_pixels": min_pixels,
                    "max_pixels": max_pixels,
                },
            }
            st["frames"].clear()

        with proactive_path.open("w", encoding="utf-8") as f:
            json.dump(results, f)

        dt = time.perf_counter() - t_b0
        vram_gb = (
            torch.cuda.max_memory_allocated() / (1024 ** 3)
            if torch.cuda.is_available()
            else 0.0
        )
        emits_summary = [len(results[s["id"]]["predictions"]) for s in batch]
        print(
            f"[Proactive] Batch {b_start//batch_size + 1} done ({len(results)}/{len(samples)} samples) "
            f"wall={dt:.1f}s max_ticks={max_ticks} emits={emits_summary} peak_vram={vram_gb:.2f}GB "
            f"({dt/max(max_ticks,1)*1000:.0f}ms/tick)",
            flush=True,
        )

    gc.collect()
    return results
