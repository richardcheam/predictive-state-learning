"""Offline Walrus + Platonic Reasoner wrapper with Orthogonal Subspace Clamping and 1-step/multi-step rollouts."""

from __future__ import annotations

import gc
import itertools
import json
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

from ap_wm.methods import clamp_hidden_state


def load_offline_platonic_assets(platonic_dir: Path, device: torch.device | str = "cpu") -> dict[str, Any]:
    """Load local offline Platonic JEPA (33M BERT-S), corpus texts/directions, and config.json."""
    import pyarrow.parquet as pq
    from safetensors.numpy import load_file as np_load_file
    from transformers import AutoModel, AutoTokenizer

    cfg = json.loads((platonic_dir / "config.json").read_text())
    jepa_dir = platonic_dir / cfg["text_jepa"]["path"]
    tok = AutoTokenizer.from_pretrained(jepa_dir, local_files_only=True)
    text_net = AutoModel.from_pretrained(jepa_dir, add_pooling_layer=False, local_files_only=True).eval().to(device)
    for p in text_net.parameters():
        p.requires_grad_(False)

    corp_dirs = np_load_file(str(platonic_dir / cfg["corpus"]["directions"]))
    texts = pq.read_table(platonic_dir / cfg["corpus"]["texts"]).column("text").to_pylist()
    ridge_k100 = np_load_file(str(platonic_dir / cfg["maps"]["100"]["file"]))
    return {
        "config": cfg,
        "tokenizer": tok,
        "text_net": text_net,
        "corpus_texts": texts,
        "corpus_dirs": np.asarray(corp_dirs["directions"], dtype=np.float64),
        "corpus_mean": np.asarray(corp_dirs["mean"], dtype=np.float64),
        "corpus_scale": float(ridge_k100["scale"]),
        "max_length": int(cfg["text_jepa"]["max_length"]),
    }


@torch.no_grad()
def embed_texts_offline(assets: dict[str, Any], texts: list[str], batch_size: int = 64) -> np.ndarray:
    """Compute [N, 384] float64 [CLS] embeddings from offline text JEPA."""
    tok = assets["tokenizer"]
    net = assets["text_net"]
    max_len = assets["max_length"]
    dev = next(net.parameters()).device
    outs = []
    for i in range(0, len(texts), batch_size):
        enc = tok(list(texts[i : i + batch_size]), truncation=True, max_length=max_len, padding="max_length", return_tensors="pt")
        enc = {k: v.to(dev) for k, v in enc.items()}
        cls = net(**enc).last_hidden_state[:, 0].detach().cpu().double().numpy()
        outs.append(cls)
    return np.concatenate(outs, axis=0)


def load_offline_walrus(inputs_dir: Path, device: torch.device | str = "cuda") -> dict[str, Any]:
    """Load frozen Walrus 1.3B weights & SamplewiseRevNormalization cleanly without internet access."""
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    from safetensors.torch import load_file

    cfg = OmegaConf.load(inputs_dir / "extended_config.yaml")
    index = dict(cfg.data.field_index_map_override)
    cfg.model.gradient_checkpointing_freq = 0
    net = instantiate(cfg.model, n_states=max(index.values()) + 1)
    state = load_file(str(inputs_dir / "walrus.safetensors"), device="cpu")
    net.load_state_dict(state, strict=True)
    del state
    gc.collect()
    net = net.eval().to(device)
    for p in net.parameters():
        p.requires_grad_(False)
    revin = instantiate(cfg.trainer.revin)()
    return {"net": net, "index": index, "revin": revin, "cfg": cfg}


def prepare_walrus_batch(
    windows: np.ndarray,
    fields: list[list[str]],
    index: dict[str, int],
    device: torch.device | str,
) -> tuple[Tensor, Tensor, Any, np.ndarray]:
    """Inflate 2D batch [B, T, H, W, C] raw array to Walrus [T, B, C_3d, H, W, 1] + WellMetadata + non-z mask."""
    from the_well.data.datasets import WellMetadata

    x = np.asarray(windows, dtype=np.float32)
    assert x.ndim == 5, f"Expected [B, T, H, W, C], got {x.shape}"
    zero = np.zeros_like(x[..., 0])
    chans = []
    names = []
    non_z_mask = []
    c = 0
    for order, group in enumerate(fields):
        for f in group:
            for comp in ["".join(p) for p in itertools.product("xyz", repeat=order)]:
                names.append(f"{f}_{comp}" if comp else f)
                is_z = "z" in comp
                chans.append(zero if is_z else x[..., c])
                non_z_mask.append(not is_z)
                if not is_z:
                    c += 1
    assert c == x.shape[-1], f"Field count mismatch: expected {c} non-z channels, got {x.shape[-1]}"
    x_5d = torch.from_numpy(np.stack(chans, -1)[:, :, :, :, None])  # [B, T, H, W, 1, C_3d]
    x_tbc = x_5d.to(device).permute(1, 0, 5, 2, 3, 4).contiguous()  # [T, B, C_3d, H, W, 1]
    ids = torch.tensor([index[f] for f in names], device=device)
    meta = WellMetadata("physics", 3, tuple(x_5d.shape[2:5]), [], [], {0: names}, {0: [], 1: [], 2: []}, [], 0, [], [])
    return x_tbc, ids, meta, np.asarray(non_z_mask, dtype=bool)


def prepare_walrus_tensor(
    window: np.ndarray,
    fields: list[list[str]],
    index: dict[str, int],
    device: torch.device | str,
) -> tuple[Tensor, Tensor, Any, np.ndarray]:
    """Inflate 2D [T, H, W, C] raw array to Walrus [T, 1, C_3d, H, W, 1] + WellMetadata + non-z mask."""
    return prepare_walrus_batch(np.asarray(window, dtype=np.float32)[None], fields, index, device)


def _strip_z_to_raw_batch(x_tbc: Tensor, non_z_mask: np.ndarray) -> np.ndarray:
    """Convert [T, B, C_3d, H, W, 1] back to [B, T, H, W, C_raw] numpy float32."""
    mask_t = torch.as_tensor(non_z_mask, device=x_tbc.device, dtype=torch.bool)
    x_raw = x_tbc[:, :, mask_t, :, :, 0].permute(1, 0, 3, 4, 2).contiguous()
    return x_raw.detach().cpu().numpy().astype(np.float32)


def _strip_z_to_raw(x_tbc: Tensor, non_z_mask: np.ndarray) -> np.ndarray:
    """Convert [T, 1, C_3d, H, W, 1] back to [T, H, W, C_raw] numpy float32."""
    return _strip_z_to_raw_batch(x_tbc, non_z_mask)[0]


@contextmanager
def _deterministic_walrus_ctx(device: torch.device | str):
    prev_prec = torch.get_float32_matmul_precision()
    prev_sdp = torch.backends.cuda.cudnn_sdp_enabled()
    np_state = np.random.get_state()
    is_cuda = str(device).startswith("cuda")
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.set_float32_matmul_precision("high")
    try:
        with (
            torch.no_grad(),
            torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=is_cuda),
            torch.random.fork_rng(devices=[device] if is_cuda else []),
        ):
            torch.manual_seed(0)
            np.random.seed(0)
            yield
    finally:
        np.random.set_state(np_state)
        torch.backends.cuda.enable_cudnn_sdp(prev_sdp)
        torch.set_float32_matmul_precision(prev_prec)


def _extract_batch(
    walrus_bundle: dict[str, Any],
    w_batch: np.ndarray,
    fields: list[list[str]],
    bcs: list[list[int]],
    *,
    need_decoded: bool,
) -> tuple[np.ndarray, np.ndarray | None]:
    net = walrus_bundle["net"]
    index = walrus_bundle["index"]
    revin = walrus_bundle["revin"]
    device = next(net.parameters()).device
    b_sz = int(w_batch.shape[0])
    bcs_one = list(bcs) + [[2, 2]]
    bcs_3d = [bcs_one for _ in range(b_sz)]

    x_raw_tbc, ids, meta, non_z_mask = prepare_walrus_batch(w_batch, fields, index, device)
    stats = revin.compute_stats(x_raw_tbc, meta, epsilon=1e-5)
    x_norm = revin.normalize_stdmean(x_raw_tbc, stats)
    captured: list[Tensor] = []

    class _StopEarly(Exception):
        pass

    def _hook(module, args, output):
        captured.append(output[0][-1].float().mean((2, 3, 4)).cpu())
        if not need_decoded:
            raise _StopEarly

    handle = net.blocks[-1].register_forward_hook(_hook)
    y_pred = None
    try:
        with _deterministic_walrus_ctx(device):
            try:
                y_pred = net(x_norm, ids, bcs_3d, metadata=meta)
            except _StopEarly:
                pass
    finally:
        handle.remove()

    z_feat = captured[0].numpy().astype(np.float32)
    if not need_decoded:
        return z_feat, None
    assert y_pred is not None
    u_next_tbc = x_raw_tbc[-1:].float() + revin.denormalize_delta(y_pred[-1:].float(), stats)
    u_next_raw = _strip_z_to_raw_batch(u_next_tbc, non_z_mask)[:, 0]  # [B, H, W, C]
    return z_feat, u_next_raw


def extract_features_and_pred_flow_batch(
    walrus_bundle: dict[str, Any],
    windows: np.ndarray,
    fields: list[list[str]],
    bcs: list[list[int]],
    *,
    compute_next_flow: bool = True,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Run frozen Walrus in batch over [B, 4, H, W, C] windows -> (z_t [B, 1408], z_next_pred [B, 1408])."""
    win_arr = np.asarray(windows, dtype=np.float32)
    z_t, u_next = _extract_batch(walrus_bundle, win_arr, fields, bcs, need_decoded=compute_next_flow)
    if not compute_next_flow or u_next is None:
        return z_t, None
    next_win = np.concatenate([win_arr[:, 1:], u_next[:, None]], axis=1)
    z_next, _ = _extract_batch(walrus_bundle, next_win, fields, bcs, need_decoded=False)
    return z_t, z_next


def extract_spaced_features_and_flow(
    walrus_bundle: dict[str, Any],
    windows: np.ndarray,
    fields: list[list[str]],
    bcs: list[list[int]],
) -> tuple[np.ndarray, np.ndarray]:
    """3-window-pass extraction: spaced windows [0, -1] for z_t & Sigma_within + 1 early-stop step for z_next_pred."""
    win_arr = np.asarray(windows, dtype=np.float32)
    spaced = win_arr[[0, -1]]  # (2, 4, H, W, C)
    z_pair, u_next_pair = _extract_batch(walrus_bundle, spaced, fields, bcs, need_decoded=True)
    assert u_next_pair is not None
    next_win0 = np.concatenate([spaced[0, 1:], u_next_pair[0][None]], axis=0)[None]  # (1, 4, H, W, C)
    z_next0, _ = _extract_batch(walrus_bundle, next_win0, fields, bcs, need_decoded=False)
    dz0 = z_next0[0] - z_pair[0]
    dz_pair = np.repeat(dz0[None], 2, axis=0)
    return z_pair, dz_pair


def extract_feature_and_pred_flow(
    walrus_bundle: dict[str, Any],
    window: np.ndarray,
    fields: list[list[str]],
    bcs: list[list[int]],
    *,
    compute_next_flow: bool = True,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Single-window convenience wrapper around extract_features_and_pred_flow_batch."""
    z_t, z_next = extract_features_and_pred_flow_batch(
        walrus_bundle,
        np.asarray(window, dtype=np.float32)[None],
        fields,
        bcs,
        compute_next_flow=compute_next_flow,
    )
    return z_t[0], (None if z_next is None else z_next[0])


def rollout_walrus_candidates(
    walrus_bundle: dict[str, Any],
    u_ctx: np.ndarray,
    u_future: np.ndarray,
    fields: list[list[str]],
    bcs: list[list[int]],
    *,
    P_theta: Tensor | None = None,
    s_theta_cands: Tensor | None = None,
    horizons: tuple[int, ...] = (1, 3, 5),
    field_rms: np.ndarray | None = None,
    max_batch: int = 4,
) -> list[dict[str, Any]]:
    """Microbatched autoregressive rollout across candidate subspace targets s_theta_cands [K, C]."""
    net = walrus_bundle["net"]
    index = walrus_bundle["index"]
    revin = walrus_bundle["revin"]
    device = next(net.parameters()).device
    max_h = max(horizons)
    assert u_future.shape[0] >= max_h, f"Need >= {max_h} future frames, got {u_future.shape[0]}"

    ctx_one = np.asarray(u_ctx, dtype=np.float32)
    rms = np.maximum(np.asarray(field_rms, dtype=np.float32), 1e-4) if field_rms is not None else np.maximum(
        np.sqrt(np.mean(np.square(ctx_one), axis=(0, 1, 2))), 1e-4
    )
    bcs_one = list(bcs) + [[2, 2]]

    if s_theta_cands is None or P_theta is None:
        k_total = 1
        s_list: list[Tensor | None] = [None]
    else:
        s_t = s_theta_cands if s_theta_cands.ndim == 2 else s_theta_cands[None]
        k_total = int(s_t.shape[0])
        s_list = [s_t[start : min(start + max_batch, k_total)] for start in range(0, k_total, max_batch)]

    results: list[dict[str, Any]] = []
    for s_chunk in s_list:
        m = 1 if s_chunk is None else int(s_chunk.shape[0])
        cur_win = np.repeat(ctx_one[None], m, axis=0)  # [m, 4, H, W, C]
        bcs_3d = [bcs_one for _ in range(m)]
        l1_by_item = [[] for _ in range(m)]
        l2_by_item = [[] for _ in range(m)]
        for step in range(max_h):
            x_raw_tbc, ids, meta, non_z_mask = prepare_walrus_batch(cur_win, fields, index, device)
            stats = revin.compute_stats(x_raw_tbc, meta, epsilon=1e-5)
            x_norm = revin.normalize_stdmean(x_raw_tbc, stats)

            def _clamp_hook(module, args, output, _sc=s_chunk):
                h_ten = output[0]
                if P_theta is not None and _sc is not None:
                    h_ten = clamp_hidden_state(h_ten, P_theta, _sc, channel_dim=2)
                return (h_ten, output[1])

            handle = net.blocks[-1].register_forward_hook(_clamp_hook)
            try:
                with _deterministic_walrus_ctx(device):
                    y_pred = net(x_norm, ids, bcs_3d, metadata=meta)
            finally:
                handle.remove()

            u_next_tbc = x_raw_tbc[-1:].float() + revin.denormalize_delta(y_pred[-1:].float(), stats)
            u_next_raw = _strip_z_to_raw_batch(u_next_tbc, non_z_mask)[:, 0]  # [m, H, W, C]
            for bi in range(m):
                diff_norm = (u_next_raw[bi] - u_future[step]) / rms
                l1_by_item[bi].append(float(np.mean(np.abs(diff_norm))))
                l2_by_item[bi].append(float(np.sqrt(np.mean(np.square(diff_norm)))))
            cur_win = np.concatenate([cur_win[:, 1:], u_next_raw[:, None]], axis=1)

        for bi in range(m):
            results.append(
                {
                    "l1_by_h": {str(h): float(np.mean(l1_by_item[bi][:h])) for h in horizons},
                    "l2_by_h": {str(h): float(np.mean(l2_by_item[bi][:h])) for h in horizons},
                    "l1_steps": l1_by_item[bi],
                    "l2_steps": l2_by_item[bi],
                }
            )
    return results


def rollout_walrus(
    walrus_bundle: dict[str, Any],
    u_ctx: np.ndarray,
    u_future: np.ndarray,
    fields: list[list[str]],
    bcs: list[list[int]],
    *,
    P_theta: Tensor | None = None,
    s_theta_h: Tensor | None = None,
    horizons: tuple[int, ...] = (1, 3, 5),
    field_rms: np.ndarray | None = None,
) -> dict[str, Any]:
    """Single-target autoregressive rollout (calls rollout_walrus_candidates cleanly)."""
    s_c = None if s_theta_h is None else (s_theta_h[None] if s_theta_h.ndim == 1 else s_theta_h)
    return rollout_walrus_candidates(
        walrus_bundle,
        u_ctx,
        u_future,
        fields,
        bcs,
        P_theta=P_theta,
        s_theta_cands=s_c,
        horizons=horizons,
        field_rms=field_rms,
        max_batch=1,
    )[0]
