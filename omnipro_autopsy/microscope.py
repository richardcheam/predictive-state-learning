"""Strictly causal continuous predictive & trivial anomaly extractors (V-JEPA 2.1, Audio-JEPA, pixel/audio deltas)."""

from __future__ import annotations

import gc
import subprocess
import sys
import time
import types
from importlib.machinery import ModuleSpec
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .constants import VJEPA2_CKPT_NAME


def decode_video_2fps_rgb(video_path: str, duration: float, resize_wh: tuple[int, int] = (384, 384)) -> tuple[np.ndarray, int]:
    """Decode frames at 0.5s intervals (0.0, 0.5, ..., max_sec) resized for fast V-JEPA + pix_diff."""
    max_t = int(round(duration))
    ts_list = [i * 0.5 for i in range(max_t * 2 + 1)]
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if fps <= 0.0 or total_frames <= 0:
        cap.release()
        raise ValueError(f"Invalid fps/frames for {video_path}")

    targets = [min(max(int(round(t * fps)), 0), total_frames - 1) for t in ts_list]
    unique_sorted = sorted(set(targets))
    cache: dict[int, np.ndarray] = {}
    cur = 0
    ptr = 0
    w, h = resize_wh
    while ptr < len(unique_sorted):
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
        if rgb.shape[1] != w or rgb.shape[0] != h:
            rgb = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)
        while ptr < len(unique_sorted) and unique_sorted[ptr] == cur:
            cache[unique_sorted[ptr]] = rgb
            ptr += 1
        cur += 1
    cap.release()
    if not cache:
        raise RuntimeError(f"Decoded 0 frames from {video_path}")
    last = next(iter(cache.values()))
    out = []
    for idx in targets:
        if idx in cache:
            last = cache[idx]
        out.append(last)
    return np.stack(out, axis=0), max_t


def compute_pix_diff_from_2fps(frames_rgb: np.ndarray, max_t: int) -> np.ndarray:
    """Strictly causal 1-fps pixel L1 difference on [0, 1] RGB frames: pix_diff[t] = mean|I_t - I_{t-1}|."""
    # Integer seconds sit at even indices 2*t in frames_rgb
    arr = frames_rgb[0 : (max_t + 1) * 2 : 2].astype(np.float32) / 255.0
    diff = np.zeros(max_t + 1, dtype=np.float32)
    if max_t >= 1 and arr.shape[0] >= 2:
        diff[1:] = np.mean(np.abs(arr[1:] - arr[:-1]), axis=(1, 2, 3))
    return diff


def extract_audio_waveform_32k(video_path: str, duration: float) -> tuple[np.ndarray, bool]:
    """Extract 32 kHz mono float32 PCM waveform via ffmpeg. Returns (waveform, has_audio)."""
    target_samples = int(round(duration * 32000)) + 32000
    cmd = [
        "ffmpeg",
        "-v", "error",
        "-i", video_path,
        "-vn",
        "-ac", "1",
        "-ar", "32000",
        "-f", "f32le",
        "pipe:1",
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    if proc.returncode != 0 or len(proc.stdout) < 4:
        return np.zeros(target_samples, dtype=np.float32), False
    wav = np.frombuffer(proc.stdout, dtype=np.float32).copy()
    if wav.size < target_samples:
        pad = np.zeros(target_samples - wav.size, dtype=np.float32)
        wav = np.concatenate([wav, pad])
    return wav, True


def compute_trivial_audio_signals(waveform: np.ndarray, max_t: int, sample_rate: int = 32000) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Strictly causal 1s-window RMS delta, RMS level, and onset spectral flux."""
    n_ticks = max_t + 1
    rms_level = np.zeros(n_ticks, dtype=np.float32)
    aud_rms = np.zeros(n_ticks, dtype=np.float32)
    aud_flux = np.zeros(n_ticks, dtype=np.float32)

    specs: list[np.ndarray] = []
    # Precompute Hann window for simple 1024-pt FFT per 1s slice (causal within [t-1, t])
    win_len = 1024
    hop = 512
    hann = np.hanning(win_len).astype(np.float32)

    for t in range(n_ticks):
        if t == 0:
            # Causal boundary: no prior 1s audio exists strictly before t=0
            seg = np.zeros(sample_rate, dtype=np.float32)
        else:
            seg = waveform[(t - 1) * sample_rate : t * sample_rate]
        if seg.size < sample_rate:
            seg = np.pad(seg, (0, sample_rate - seg.size))
        rms_level[t] = float(np.sqrt(np.mean(seg ** 2) + 1e-12))

        # Frame STFT magnitude averaged across the 1s causal window
        n_frames = max(1, (seg.size - win_len) // hop + 1)
        frames = np.lib.stride_tricks.sliding_window_view(seg, win_len)[::hop][:n_frames]
        mag = np.abs(np.fft.rfft(frames * hann[None, :], axis=1))
        log_mag = np.log(mag.mean(axis=0) + 1e-6).astype(np.float32)
        specs.append(log_mag)

    for t in range(2, n_ticks):
        aud_rms[t] = float(abs(rms_level[t] - rms_level[t - 1]))
        aud_flux[t] = float(np.mean(np.maximum(specs[t] - specs[t - 1], 0.0)))
    if n_ticks >= 2:
        aud_rms[1] = float(rms_level[1])
        aud_flux[1] = float(np.mean(np.maximum(specs[1] - specs[0], 0.0)))

    return aud_rms, aud_flux, rms_level


def load_vjepa21_models(inputs_dir: Path, vjepa2_root: str = "/opt/vjepa2", device: str = "cuda"):
    """Instantiate frozen V-JEPA 2.1 ViT-L/384 ema_encoder + 12-layer predictor from local checkpoint."""
    import importlib

    for cached in list(sys.modules):
        if cached == "src" or cached.startswith("src."):
            del sys.modules[cached]
    sys.path[:] = [p for p in sys.path if "audio_jepa" not in p and p != vjepa2_root]
    sys.path.insert(0, vjepa2_root)
    importlib.invalidate_caches()
    from src.hub.backbones import _clean_backbone_key, _make_vjepa2_1_model, vjepa2_1_teacher_embed_dim

    encoder, predictor = _make_vjepa2_1_model(
        model_name="vjepa2_1_vit_large_384",
        checkpoint_key="ema_encoder",
        img_size=384,
        predictor_depth=12,
        predictor_num_mask_tokens=8,
        n_output_distillation=1,
        return_all_tokens=True,
        teacher_embed_dim=vjepa2_1_teacher_embed_dim,
        pretrained=False,
    )
    ckpt_path = inputs_dir / VJEPA2_CKPT_NAME
    sd = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    encoder_sd = _clean_backbone_key(dict(sd["ema_encoder"]))
    predictor_sd = _clean_backbone_key(dict(sd["predictor"]))
    encoder.load_state_dict(encoder_sd, strict=True)
    predictor.load_state_dict(predictor_sd, strict=True)

    if device.startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    # Keep weights in float32; V-JEPA 2.1 RoPE produces float32 q/k so autocast handles bf16 uniformly.
    encoder = encoder.to(device=device, dtype=torch.float32).eval()
    predictor = predictor.to(device=device, dtype=torch.float32).eval()
    for p in encoder.parameters():
        p.requires_grad_(False)
    for p in predictor.parameters():
        p.requires_grad_(False)
    return encoder, predictor


_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)


def _prepare_causal_tubelets(frames_2fps: np.ndarray, max_t: int) -> np.ndarray:
    """Build causal 2-frame tubelet tensor of shape (max_t + 1, 3, 2, 384, 384) normalized in float32."""
    # Convert (N, 384, 384, 3) uint8 -> (N, 3, 384, 384) float32 normalized
    imgs = frames_2fps.transpose(0, 3, 1, 2).astype(np.float32) / 255.0
    imgs = (imgs - _IMAGENET_MEAN) / _IMAGENET_STD
    tubelets = np.empty((max_t + 1, 3, 2, imgs.shape[2], imgs.shape[3]), dtype=np.float32)
    # Causal tubelet t pairs (frame at max(0, t-0.5), frame at t) = (idx max(0, 2*t - 1), idx 2*t)
    tubelets[0, :, 0] = imgs[0]
    tubelets[0, :, 1] = imgs[0]
    for t in range(1, max_t + 1):
        tubelets[t, :, 0] = imgs[2 * t - 1]
        tubelets[t, :, 1] = imgs[min(2 * t, imgs.shape[0] - 1)]
    return tubelets


@torch.inference_mode()
def compute_vjepa_signals_for_clip_batch(
    encoder,
    predictor,
    tubelets: np.ndarray,
    batch_size: int = 24,
    n_sp: int = 576,
    stride: int = 2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute strictly causal vjepa_shift, vjepa_surprise (L1), and vjepa_surprise_l2 over t=0..max_t."""
    device = next(encoder.parameters()).device
    n_ticks = tubelets.shape[0]
    use_bf16_amp = device.type == "cuda"

    vjepa_shift = np.zeros(n_ticks, dtype=np.float32)
    vjepa_surp = np.zeros(n_ticks, dtype=np.float32)
    vjepa_surp_l2 = np.zeros(n_ticks, dtype=np.float32)

    eval_ticks = list(range(0, n_ticks, max(1, stride)))
    masks_x_past = torch.arange(0, 3 * n_sp, device=device, dtype=torch.long).unsqueeze(0)
    masks_y_tgt = torch.arange(3 * n_sp, 4 * n_sp, device=device, dtype=torch.long).unsqueeze(0)
    masks_x_full = torch.arange(0, 4 * n_sp, device=device, dtype=torch.long).unsqueeze(0)
    masks_y_dummy = torch.tensor([[4 * n_sp]], device=device, dtype=torch.long)

    def _run_batch(clip_t, mx_p, my_t, mx_f, my_d, amp_on: bool):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_on):
            z_past = encoder(clip_t, masks=mx_p)
            x_pred, _ = predictor(z_past, mx_p, my_t, mod="video", mask_index=0)
            z_obs = encoder(clip_t)
            z_prev = F.layer_norm(z_obs[:, 2 * n_sp : 3 * n_sp, :], (z_obs.shape[-1],)).mean(dim=1)
            z_curr = F.layer_norm(z_obs[:, 3 * n_sp : 4 * n_sp, :], (z_obs.shape[-1],)).mean(dim=1)
            shift_vals = torch.norm(z_curr - z_prev, dim=-1).float().cpu().numpy()
            _, x_ctx = predictor(z_obs, mx_f, my_d, mod="video", mask_index=0)
            x_obs_t = x_ctx[:, 3 * n_sp : 4 * n_sp, :]
            xp_norm = F.layer_norm(x_pred.float(), (x_pred.shape[-1],))
            xo_norm = F.layer_norm(x_obs_t.float(), (x_obs_t.shape[-1],))
            diff = xp_norm - xo_norm
            l1_vals = diff.abs().mean(dim=(1, 2)).float().cpu().numpy()
            l2_vals = torch.sqrt((diff ** 2).mean(dim=(1, 2)) + 1e-12).float().cpu().numpy()
        return shift_vals, l1_vals, l2_vals

    for b0 in range(0, len(eval_ticks), batch_size):
        sub_ticks = eval_ticks[b0 : b0 + batch_size]
        bs = len(sub_ticks)
        # Build 4-tubelet causal windows ending at t: [max(0, t-3), max(0, t-2), max(0, t-1), t]
        wins = np.empty((bs, 3, 8, tubelets.shape[3], tubelets.shape[4]), dtype=np.float32)
        for idx, t in enumerate(sub_ticks):
            t_idxs = [max(0, t - 3), max(0, t - 2), max(0, t - 1), t]
            wins[idx] = np.concatenate([tubelets[ti] for ti in t_idxs], axis=1)

        clip_t = torch.from_numpy(wins).to(device=device, dtype=torch.float32)
        mx_p = masks_x_past.expand(bs, -1)
        my_t = masks_y_tgt.expand(bs, -1)
        mx_f = masks_x_full.expand(bs, -1)
        my_d = masks_y_dummy.expand(bs, -1)

        try:
            shift_vals, l1_vals, l2_vals = _run_batch(clip_t, mx_p, my_t, mx_f, my_d, use_bf16_amp)
        except RuntimeError as exc:
            if b0 == 0 and use_bf16_amp:
                print(f"[V-JEPA] bf16 autocast failed ({exc}); falling back to TF32 float32.", flush=True)
                use_bf16_amp = False
                shift_vals, l1_vals, l2_vals = _run_batch(clip_t, mx_p, my_t, mx_f, my_d, False)
            else:
                raise

        for idx, t in enumerate(sub_ticks):
            vjepa_shift[t] = shift_vals[idx]
            vjepa_surp[t] = l1_vals[idx]
            vjepa_surp_l2[t] = l2_vals[idx]

    # Strictly causal zero-order hold for skipped ticks (never reads future timestamps)
    if stride > 1:
        eval_set = set(eval_ticks)
        for t in range(1, n_ticks):
            if t not in eval_set:
                vjepa_shift[t] = vjepa_shift[t - 1]
                vjepa_surp[t] = vjepa_surp[t - 1]
                vjepa_surp_l2[t] = vjepa_surp_l2[t - 1]

    vjepa_shift[0] = 0.0
    return vjepa_shift, vjepa_surp, vjepa_surp_l2


def install_audio_jepa_flash_shim() -> None:
    """Install torch SDPA replacement matching flash_attn.modules.mha.MHA parameter names (qkv, proj)."""

    class SdpaMHA(nn.Module):
        def __init__(
            self,
            embed_dim: int,
            num_heads: int,
            dropout: float = 0.0,
            qkv_proj_bias: bool = True,
            use_flash_attn: bool = False,
            **_ignore,
        ) -> None:
            super().__init__()
            self.embed_dim = embed_dim
            self.num_heads = num_heads
            self.head_dim = embed_dim // num_heads
            self.dropout = dropout
            self.qkv = nn.Linear(embed_dim, 3 * embed_dim, bias=qkv_proj_bias)
            self.proj = nn.Linear(embed_dim, embed_dim, bias=True)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            b, n, d = x.shape
            qkv = self.qkv(x).view(b, n, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
            q, k, v = qkv.unbind(0)
            out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)
            return self.proj(out.transpose(1, 2).reshape(b, n, d))

    def _mk(name: str) -> types.ModuleType:
        m = types.ModuleType(name)
        m.__spec__ = ModuleSpec(name, loader=None)
        return m

    fa = _mk("flash_attn")
    fa.__version__ = "0.0.0-sdpa-shim"
    mods = _mk("flash_attn.modules")
    mha = _mk("flash_attn.modules.mha")
    mha.MHA = SdpaMHA
    sys.modules["flash_attn"] = fa
    sys.modules["flash_attn.modules"] = mods
    sys.modules["flash_attn.modules.mha"] = mha


def load_audio_jepa_encoder(inputs_dir: Path, audio_jepa_root: str = "/opt/audio_jepa", device: str = "cuda"):
    """Load ltuncay/Audio-JEPA ViT-B encoder strictly from local JEPA.ckpt."""
    install_audio_jepa_flash_shim()
    root = Path(audio_jepa_root).resolve()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    for cached in list(sys.modules):
        if cached == "src" or cached.startswith("src."):
            del sys.modules[cached]
    for name in (
        "src",
        "src.utils",
        "src.models",
        "src.models.components",
        "src.masks",
        "src.masks.components",
    ):
        m = types.ModuleType(name)
        m.__path__ = [str(root / name.replace(".", "/"))]
        sys.modules[name] = m

    from src.models.components.vision_transformer import VisionTransformer

    encoder = VisionTransformer(
        input_size=(256, 128),
        patch_size=(16, 16),
        in_chans=1,
        embed_dim=768,
        depth=12,
        num_heads=12,
        mlp_ratio=4.0,
        use_flash_attn=False,
    )
    ckpt = torch.load(str(inputs_dir / "audio-jepa" / "JEPA.ckpt"), map_location="cpu", weights_only=False)
    raw_sd = ckpt.get("state_dict", ckpt)
    enc_sd = {
        k[len("encoder.") :]: v
        for k, v in raw_sd.items()
        if k.startswith("encoder.") and not k.startswith("encoder_")
    }
    encoder.load_state_dict(enc_sd, strict=True)
    encoder = encoder.to(device=device).eval()
    for p in encoder.parameters():
        p.requires_grad_(False)
    return encoder


def _audio_jepa_mel(wav_10s: torch.Tensor) -> torch.Tensor:
    """Compute exact (1, 256, 128) Kaldi fbank expected by ltuncay/Audio-JEPA."""
    import torchaudio

    hop_ms = (10 * 1000.0) / 256.0
    frame_ms = 2.5 * hop_ms
    spec = torchaudio.compliance.kaldi.fbank(
        wav_10s - wav_10s.mean(),
        sample_frequency=32000,
        frame_length=frame_ms,
        frame_shift=hop_ms,
        num_mel_bins=128,
        low_freq=20,
        high_freq=16000,
        use_log_fbank=True,
        window_type="hanning",
    )
    if spec.shape[0] < 256:
        spec = F.pad(spec, (0, 0, 0, 256 - spec.shape[0]))
    elif spec.shape[0] > 256:
        spec = spec[:256]
    return spec.unsqueeze(0)


@torch.inference_mode()
def compute_audio_jepa_shift(
    encoder,
    waveform: np.ndarray,
    max_t: int,
    sample_rate: int = 32000,
    batch_size: int = 64,
) -> np.ndarray:
    """Strictly causal 1s Audio-JEPA shift: ||LN(a_t) - LN(a_{t-1})||_2 using trailing 10s window [t-10, t]."""
    device = next(encoder.parameters()).device
    n_ticks = max_t + 1
    win_samples = 10 * sample_rate
    specs = []
    for t in range(n_ticks):
        if t == 0:
            padded = np.zeros(win_samples, dtype=np.float32)
        else:
            end_s = t * sample_rate
            start_s = max(0, end_s - win_samples)
            seg = waveform[start_s:end_s]
            if seg.size < win_samples:
                padded = np.zeros(win_samples, dtype=np.float32)
                padded[-seg.size :] = seg
            else:
                padded = seg
        specs.append(_audio_jepa_mel(torch.from_numpy(padded).unsqueeze(0)))

    spec_tensor = torch.stack(specs, dim=0)  # (T, 1, 256, 128)
    embs = []
    for b0 in range(0, n_ticks, batch_size):
        xb = spec_tensor[b0 : b0 + batch_size].to(device=device)
        out = encoder(xb)  # (B, 128, 768) -> (B, 16_time, 8_freq, 768)
        b_sz = out.shape[0]
        # Trailing 2 temporal patches (~1.25s ending at t)
        pooled = out.view(b_sz, 16, 8, 768)[:, -2:, :, :].mean(dim=(1, 2))
        pooled = F.layer_norm(pooled, (768,))
        embs.append(pooled.float().cpu().numpy())

    a = np.concatenate(embs, axis=0)
    shifts = np.zeros(n_ticks, dtype=np.float32)
    if n_ticks >= 2:
        shifts[1:] = np.linalg.norm(a[1:] - a[:-1], axis=-1)
    return shifts


def _save_signals_npz(path: Path, signals: dict[str, dict[str, np.ndarray]]) -> None:
    flat: dict[str, np.ndarray] = {}
    for vid, d in signals.items():
        for k, v in d.items():
            flat[f"{vid}__{k}"] = v
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **flat)
    tmp.replace(path)


def _load_signals_npz(path: Path) -> dict[str, dict[str, np.ndarray]]:
    out: dict[str, dict[str, np.ndarray]] = {}
    with np.load(path) as data:
        for key in data.files:
            vid, sname = key.split("__", 1)
            out.setdefault(vid, {})[sname] = np.array(data[key])
    return out


def run_microscope_pipeline(
    samples: list[dict[str, Any]],
    inputs_dir: Path,
    out_dir: Path,
    vjepa2_root: str = "/opt/vjepa2",
    audio_jepa_root: str = "/opt/audio_jepa",
    device: str = "cuda",
    checkpoint_every: int = 8,
    soft_deadline_fn=None,
    reuse_audio_ckpt: Path | None = None,
) -> dict[str, dict[str, np.ndarray]]:
    """Run Audio-JEPA + trivial audio first (~2m, or reuse verified ckpt), then V-JEPA 2.1 + pix_diff with prefetch & every-8 checkpointing."""
    from concurrent.futures import ThreadPoolExecutor

    out_dir.mkdir(parents=True, exist_ok=True)
    signals: dict[str, dict[str, np.ndarray]] = {}

    if reuse_audio_ckpt is not None and reuse_audio_ckpt.is_file():
        loaded = _load_signals_npz(reuse_audio_ckpt)
        missing = [s["video_id"] for s in samples if s["video_id"] not in loaded]
        if not missing:
            for s in samples:
                vid = s["video_id"]
                signals[vid] = dict(loaded[vid])
            print(
                f"[Microscope] Reused Audio-JEPA checkpoint {reuse_audio_ckpt.name} for {len(signals)}/{len(samples)} videos.",
                flush=True,
            )
        else:
            print(f"[Microscope] Audio ckpt missing {len(missing)} videos; recomputing Audio-JEPA.", flush=True)

    if len(signals) < len(samples):
        # Stage 3 first (fast ~2 min): Audio-JEPA + aud_rms + aud_flux across all videos
        print("[Microscope] Loading Audio-JEPA ViT-B encoder...", flush=True)
        aj_enc = load_audio_jepa_encoder(inputs_dir, audio_jepa_root=audio_jepa_root, device=device)
        t_stage3 = time.perf_counter()
        for idx, s in enumerate(samples):
            vid = s["video_id"]
            if vid in signals:
                continue
            vpath = str(inputs_dir / s["local_video_relpath"])
            dur = float(s.get("duration", 0.0))
            max_t = int(round(dur))
            wav, has_audio = extract_audio_waveform_32k(vpath, dur)
            if has_audio:
                aud_rms, aud_flux, aud_rms_lvl = compute_trivial_audio_signals(wav, max_t)
                aj_shift = compute_audio_jepa_shift(aj_enc, wav, max_t)
            else:
                z = np.zeros(max_t + 1, dtype=np.float32)
                aud_rms, aud_flux, aud_rms_lvl, aj_shift = z, z, z, z
            signals[vid] = {
                "has_audio": np.array([1 if has_audio else 0], dtype=np.int8),
                "aud_rms": aud_rms,
                "aud_flux": aud_flux,
                "aud_rms_level": aud_rms_lvl,
                "audio_jepa_shift": aj_shift,
            }
            if idx == 0 or (idx + 1) % 16 == 0 or (idx + 1) == len(samples):
                print(f"[Microscope/Audio] [{idx+1}/{len(samples)}] {vid} has_audio={has_audio}", flush=True)

        del aj_enc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        _save_signals_npz(out_dir / f"ckpt_audio_{len(samples):02d}.npz", signals)
        print(f"[Microscope] Audio-JEPA stage finished in {time.perf_counter() - t_stage3:.1f}s", flush=True)

    # Stage 2: V-JEPA 2.1 + pix_diff with 1-thread CPU decode prefetch + checkpoint every 8 videos
    print("[Microscope] Loading V-JEPA 2.1 (ema_encoder + 12-layer predictor)...", flush=True)
    vj_enc, vj_pred = load_vjepa21_models(inputs_dir, vjepa2_root=vjepa2_root, device=device)
    t_stage2 = time.perf_counter()

    def _prep_video(s_item: dict[str, Any]):
        vpath = str(inputs_dir / s_item["local_video_relpath"])
        dur = float(s_item.get("duration", 0.0))
        frames_2fps, max_t = decode_video_2fps_rgb(vpath, dur, resize_wh=(384, 384))
        pix_diff = compute_pix_diff_from_2fps(frames_2fps, max_t)
        tubelets = _prepare_causal_tubelets(frames_2fps, max_t)
        return max_t, pix_diff, tubelets

    completed_vjepa = 0
    with ThreadPoolExecutor(max_workers=1) as ex:
        fut = ex.submit(_prep_video, samples[0]) if samples else None
        for idx, s in enumerate(samples):
            if soft_deadline_fn and soft_deadline_fn():
                print(
                    f"[Microscope/V-JEPA] Soft deadline reached after {completed_vjepa}/{len(samples)} videos; stopping cleanly.",
                    flush=True,
                )
                break
            vid = s["video_id"]
            t0 = time.perf_counter()
            max_t, pix_diff, tubelets = fut.result()
            if idx + 1 < len(samples):
                fut = ex.submit(_prep_video, samples[idx + 1])
            vj_shift, vj_surp, vj_surp_l2 = compute_vjepa_signals_for_clip_batch(
                vj_enc, vj_pred, tubelets, batch_size=32, stride=2
            )
            signals[vid]["pix_diff"] = pix_diff
            signals[vid]["vjepa_shift"] = vj_shift
            signals[vid]["vjepa_surprise"] = vj_surp
            signals[vid]["vjepa_surprise_l2"] = vj_surp_l2
            completed_vjepa += 1
            if idx == 0 or completed_vjepa % checkpoint_every == 0 or completed_vjepa == len(samples):
                vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0
                print(
                    f"[Microscope/V-JEPA] [{completed_vjepa}/{len(samples)}] {vid} (dur={max_t}s) "
                    f"wall={time.perf_counter() - t0:.2f}s peak_vram={vram_gb:.2f}GB",
                    flush=True,
                )
            if completed_vjepa % checkpoint_every == 0 or completed_vjepa == len(samples):
                ckpt_path = out_dir / f"ckpt_microscope_{completed_vjepa:02d}.npz"
                partial = {k: v for k, v in signals.items() if "vjepa_surprise" in v}
                _save_signals_npz(ckpt_path, partial)
                print(f"[Microscope] Saved checkpoint {ckpt_path.name} ({len(partial)} videos)", flush=True)

    del vj_enc, vj_pred
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(
        f"[Microscope] V-JEPA 2.1 stage finished ({completed_vjepa}/{len(samples)}) in {time.perf_counter() - t_stage2:.1f}s",
        flush=True,
    )

    complete_signals = {k: v for k, v in signals.items() if "vjepa_surprise" in v}
    _save_signals_npz(out_dir / "microscope_signals.npz", complete_signals)
    return complete_signals
