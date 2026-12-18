"""SHA-256-verified loader and frozen wrapper for LeWM PushT."""

from __future__ import annotations

import hashlib
import json
import types
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from nig_cwm.whitening import LatentPreWhitener

# Pinned HF artifact digests:
# - quentinll/lewm-pusht @ 22b330c28c27ead4bfd1888615af1340e3fe9052
LEWM_WEIGHTS_SHA256 = "48938400ae3464c9680731287f583a9cb516f55a8ec64ea13a91be47fb15b607"
LEWM_CONFIG_SHA256: str | None = None  # verified from HF commit if provided
# - quentinll/lewm-pusht dataset @ 655cd446b9929369d7d406001da85c15d1457850
PUSHT_H5_ZST_SHA256 = "7cfbd6d90fa2f27876379a5ff169715a36ed82edbda64f9e5b5bfa34d212f318"

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            buf = f.read(chunk_size)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def verify_sha256(path: Path, expected: str) -> str:
    actual = sha256_file(path)
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for {path}: got {actual}, expected {expected}")
    return actual


def _patch_transformers_vit_pickle_compat() -> None:
    """Restore legacy ViT class names used by serialized checkpoints (from AnyGoal)."""
    try:
        from transformers.models.vit import modeling_vit
        from transformers.pytorch_utils import apply_chunking_to_forward
    except ImportError:
        return
    if hasattr(modeling_vit, "ViTMLP"):
        return

    class ViTMLP(nn.Module):
        def __init__(self, config) -> None:
            super().__init__()
            self.chunk_size_feed_forward = config.chunk_size_feed_forward
            self.seq_len_dim = 1
            self.intermediate = modeling_vit.ViTIntermediate(config)
            self.output = modeling_vit.ViTOutput(config)
            self.layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)

        def forward(self, hidden_states: Tensor, input_tensor: Tensor) -> Tensor:
            if hasattr(self, "fc1") and hasattr(self, "fc2"):
                hidden_states = self.fc1(hidden_states)
                hidden_states = self.activation_fn(hidden_states)
                return self.fc2(hidden_states)
            layer_output = self.layernorm(hidden_states)
            layer_output = apply_chunking_to_forward(
                self.feed_forward_chunk, self.chunk_size_feed_forward, self.seq_len_dim, layer_output
            )
            return self.output(layer_output, input_tensor)

        def feed_forward_chunk(self, hidden_states: Tensor) -> Tensor:
            return self.intermediate(hidden_states)

    ViTMLP.__module__ = modeling_vit.__name__
    modeling_vit.ViTMLP = ViTMLP


def _patch_loaded_model_compat(model: nn.Module) -> None:
    """Patch serialized HF ViT objects across Transformers minor versions."""
    for module in model.modules():
        config = getattr(module, "config", None)
        if config is None:
            continue
        if not hasattr(config, "output_attentions"):
            config.output_attentions = getattr(config, "_output_attentions", False)
        if not hasattr(config, "output_hidden_states"):
            config.output_hidden_states = getattr(config, "_output_hidden_states", False)
        if not hasattr(config, "use_return_dict"):
            config.__dict__["use_return_dict"] = getattr(config, "return_dict", True)

    vit = getattr(model, "encoder", None)
    if vit is None or not hasattr(vit, "layers") or hasattr(vit, "encoder"):
        return

    def legacy_attention_forward(attention, hidden_states: Tensor, output_attentions: bool):
        bsz, seq_len, hidden_dim = hidden_states.shape
        num_heads, head_dim = attention.num_attention_heads, attention.head_dim

        def shape(states: Tensor) -> Tensor:
            return states.view(bsz, seq_len, num_heads, head_dim).transpose(1, 2)

        q = shape(attention.q_proj(hidden_states))
        k = shape(attention.k_proj(hidden_states))
        v = shape(attention.v_proj(hidden_states))
        scores = torch.matmul(q, k.transpose(-1, -2)) * attention.scaling
        probs = F.dropout(torch.softmax(scores, dim=-1), p=attention.attention_dropout, training=attention.training)
        ctx = torch.matmul(probs, v).transpose(1, 2).contiguous().view(bsz, seq_len, hidden_dim)
        return attention.o_proj(ctx), probs if output_attentions else None

    def legacy_layer_forward(layer, hidden_states: Tensor, output_attentions: bool):
        attn_out, attn_probs = legacy_attention_forward(
            layer.attention, layer.layernorm_before(hidden_states), output_attentions
        )
        hidden_states = hidden_states + layer.dropout(attn_out)
        mlp_out = layer.mlp(layer.layernorm_after(hidden_states))
        return hidden_states + layer.dropout(mlp_out), attn_probs

    def legacy_vit_forward(
        self,
        pixel_values=None,
        bool_masked_pos=None,
        head_mask=None,
        output_attentions=None,
        output_hidden_states=None,
        interpolate_pos_encoding=None,
        return_dict=None,
    ):
        from transformers.modeling_outputs import BaseModelOutputWithPooling

        output_attentions = self.config.output_attentions if output_attentions is None else output_attentions
        output_hidden_states = (
            self.config.output_hidden_states if output_hidden_states is None else output_hidden_states
        )
        return_dict = (
            getattr(self.config, "use_return_dict", getattr(self.config, "return_dict", True))
            if return_dict is None
            else return_dict
        )
        hidden_states = self.embeddings(
            pixel_values, bool_masked_pos=bool_masked_pos, interpolate_pos_encoding=interpolate_pos_encoding
        )
        all_hidden = () if output_hidden_states else None
        all_attn = () if output_attentions else None
        for layer in self.layers:
            if output_hidden_states:
                all_hidden = all_hidden + (hidden_states,)
            hidden_states, attn_probs = legacy_layer_forward(layer, hidden_states, output_attentions)
            if output_attentions:
                all_attn = all_attn + (attn_probs,)
        if output_hidden_states:
            all_hidden = all_hidden + (hidden_states,)
        seq_out = self.layernorm(hidden_states)
        if not return_dict:
            out = (seq_out, None)
            if output_hidden_states:
                out = out + (all_hidden,)
            if output_attentions:
                out = out + (all_attn,)
            return out
        return BaseModelOutputWithPooling(
            last_hidden_state=seq_out, pooler_output=None, hidden_states=all_hidden, attentions=all_attn
        )

    vit.pooler = None
    vit.forward = types.MethodType(legacy_vit_forward, vit)


def _remap_legacy_vit_key(key: str) -> str:
    key = key.replace("encoder.encoder.layer.", "encoder.layers.")
    for old, new in (
        (".attention.attention.query.", ".attention.q_proj."),
        (".attention.attention.key.", ".attention.k_proj."),
        (".attention.attention.value.", ".attention.v_proj."),
        (".attention.output.dense.", ".attention.o_proj."),
        (".intermediate.dense.", ".mlp.fc1."),
        (".output.dense.", ".mlp.fc2."),
    ):
        key = key.replace(old, new)
    return key


def _build_lewm_from_config(cfg: dict[str, Any]) -> nn.Module:
    import stable_pretraining as spt
    from stable_worldmodel.wm.lewm import LeWM
    from stable_worldmodel.wm.lewm.module import Embedder, MLP, Predictor

    enc_cfg = cfg["encoder"]
    pred_cfg = cfg["predictor"]
    act_cfg = cfg["action_encoder"]
    proj_cfg = cfg["projector"]
    pproj_cfg = cfg["pred_proj"]

    encoder = spt.backbone.utils.vit_hf(
        enc_cfg["size"],
        patch_size=int(enc_cfg["patch_size"]),
        image_size=int(enc_cfg["image_size"]),
        pretrained=bool(enc_cfg.get("pretrained", False)),
        use_mask_token=bool(enc_cfg.get("use_mask_token", False)),
    )
    predictor = Predictor(
        num_frames=int(pred_cfg["num_frames"]),
        input_dim=int(pred_cfg["input_dim"]),
        hidden_dim=int(pred_cfg["hidden_dim"]),
        output_dim=int(pred_cfg["output_dim"]),
        depth=int(pred_cfg["depth"]),
        heads=int(pred_cfg["heads"]),
        mlp_dim=int(pred_cfg["mlp_dim"]),
        dim_head=int(pred_cfg["dim_head"]),
        dropout=float(pred_cfg["dropout"]),
        emb_dropout=float(pred_cfg["emb_dropout"]),
    )
    action_encoder = Embedder(input_dim=int(act_cfg["input_dim"]), emb_dim=int(act_cfg["emb_dim"]))
    projector = MLP(
        input_dim=int(proj_cfg["input_dim"]),
        hidden_dim=int(proj_cfg["hidden_dim"]),
        output_dim=int(proj_cfg["output_dim"]),
        norm_fn=nn.BatchNorm1d,
    )
    pred_proj = MLP(
        input_dim=int(pproj_cfg["input_dim"]),
        hidden_dim=int(pproj_cfg["hidden_dim"]),
        output_dim=int(pproj_cfg["output_dim"]),
        norm_fn=nn.BatchNorm1d,
    )
    return LeWM(
        encoder=encoder,
        predictor=predictor,
        action_encoder=action_encoder,
        projector=projector,
        pred_proj=pred_proj,
    )


class FrozenLeWMWrapper(nn.Module):
    """Frozen LeWM PushT encoder, nominal predictor P_0, action scaler, and ZCA whitener."""

    def __init__(
        self,
        lewm: nn.Module,
        whitener: LatentPreWhitener,
        action_mean: np.ndarray,
        action_std: np.ndarray,
        action_block: int = 5,
    ) -> None:
        super().__init__()
        self.lewm = lewm.eval()
        for p in self.lewm.parameters():
            p.requires_grad_(False)
        self.whitener = whitener
        self.action_block = int(action_block)
        self.register_buffer("act_mean", torch.as_tensor(action_mean, dtype=torch.float32))
        self.register_buffer("act_std", torch.as_tensor(action_std, dtype=torch.float32))
        self.register_buffer("img_mean", torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("img_std", torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1))

    @property
    def embed_dim(self) -> int:
        return self.whitener.dim

    @property
    def history_size(self) -> int:
        return int(getattr(self.lewm.predictor, "num_frames", 3))

    def preprocess_rgb(self, rgb: np.ndarray | Tensor) -> Tensor:
        """Convert uint8/float (..., H, W, 3) RGB images to normalized (..., 3, 224, 224)."""
        t = torch.as_tensor(rgb, device=self.img_mean.device)
        if t.ndim == 3:
            t = t.unsqueeze(0)
        if t.shape[-1] == 3:
            t = t.permute(*range(t.ndim - 3), -1, -3, -2)
        if t.dtype == torch.uint8:
            t = t.float() / 255.0
        else:
            t = t.float()
            if t.max() > 1.0:
                t = t / 255.0
        lead = t.shape[:-3]
        t = t.reshape(-1, *t.shape[-3:])
        if t.shape[-2:] != (224, 224):
            t = F.interpolate(t, size=(224, 224), mode="bilinear", align_corners=False)
        t = (t - self.img_mean) / self.img_std
        return t.reshape(*lead, 3, 224, 224)

    @torch.no_grad()
    def encode_rgb(self, rgb: np.ndarray | Tensor) -> Tensor:
        """Encode RGB frames (..., H, W, 3) to raw 192-D LeWM embeddings."""
        pix = self.preprocess_rgb(rgb)
        lead = pix.shape[:-3]
        flat = pix.reshape(-1, 3, 224, 224).to(next(self.lewm.encoder.parameters()).dtype)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=flat.is_cuda):
            out = self.lewm.encoder(flat, interpolate_pos_encoding=True)
            cls_tok = out.last_hidden_state[:, 0]
            emb = self.lewm.projector(cls_tok)
        return emb.float().reshape(*lead, -1)

    def whiten(self, raw_emb: Tensor) -> Tensor:
        return self.whitener(raw_emb)

    def unwhiten(self, z: Tensor) -> Tensor:
        return self.whitener.unwhiten(z)

    def standardize_diag(self, raw_emb: Tensor) -> Tensor:
        return self.whitener.standardize_diag(raw_emb)

    def scale_action_block(self, raw_actions: Tensor) -> Tensor:
        """Standardize (..., action_block, 2) or (..., 10) raw actions into scaled 10-D block."""
        if raw_actions.shape[-1] == 2 and raw_actions.shape[-2] == self.action_block:
            scaled = (raw_actions - self.act_mean) / self.act_std
            return scaled.reshape(*raw_actions.shape[:-2], self.action_block * 2)
        if raw_actions.shape[-1] == self.action_block * 2:
            reshaped = raw_actions.reshape(*raw_actions.shape[:-1], self.action_block, 2)
            scaled = (reshaped - self.act_mean) / self.act_std
            return scaled.reshape(*raw_actions.shape)
        raise ValueError(f"Expected action block shape (..., {self.action_block}, 2) or (..., 10), got {raw_actions.shape}")

    def inverse_scale_action_block(self, scaled_actions: Tensor) -> Tensor:
        """Map standardized (..., action_block, 2) or (..., 10) actions back to raw env space."""
        if scaled_actions.shape[-1] == 2 and scaled_actions.shape[-2] == self.action_block:
            raw = (scaled_actions * self.act_std) + self.act_mean
            return raw
        if scaled_actions.shape[-1] == self.action_block * 2:
            reshaped = scaled_actions.reshape(*scaled_actions.shape[:-1], self.action_block, 2)
            raw = (reshaped * self.act_std) + self.act_mean
            return raw.reshape(*scaled_actions.shape)
        raise ValueError(
            f"Expected scaled action block shape (..., {self.action_block}, 2) or (..., 10), got {scaled_actions.shape}"
        )

    @torch.no_grad()
    def encode_scaled_action_block(self, scaled_actions: Tensor) -> Tensor:
        """Encode already-standardized action blocks (..., 5, 2) or (..., 10) -> (..., 192)."""
        if scaled_actions.shape[-1] == 2 and scaled_actions.shape[-2] == self.action_block:
            scaled_10d = scaled_actions.reshape(*scaled_actions.shape[:-2], self.action_block * 2)
        elif scaled_actions.shape[-1] == self.action_block * 2:
            scaled_10d = scaled_actions
        else:
            raise ValueError(
                f"Expected scaled action block shape (..., {self.action_block}, 2) or (..., 10), got {scaled_actions.shape}"
            )
        lead = scaled_10d.shape[:-1]
        seq = scaled_10d.reshape(-1, 1, scaled_10d.shape[-1])
        emb = self.lewm.action_encoder(seq).squeeze(1)
        return emb.reshape(*lead, -1)

    @torch.no_grad()
    def encode_action_block(self, raw_actions: Tensor) -> Tensor:
        """Encode raw action blocks (..., 5, 2) or (..., 10) -> (..., 192) action embeddings."""
        scaled_10d = self.scale_action_block(raw_actions)
        return self.encode_scaled_action_block(scaled_10d)

    def forward_predictor_raw(
        self,
        raw_emb_hist: Tensor,
        act_emb_hist: Tensor,
        cond_add: Tensor | None = None,
    ) -> Tensor:
        """Differentiable forward pass through frozen predictor P_0 wrt cond_add."""
        hs = self.history_size
        raw_h = raw_emb_hist[:, -hs:]
        act_h = act_emb_hist[:, -hs:]
        if cond_add is not None:
            act_h = act_h + cond_add.unsqueeze(1)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=raw_h.is_cuda):
            preds = self.lewm.predict(raw_h, act_h)
        return preds[:, -1].float()

    @torch.no_grad()
    def predict_next_raw(
        self,
        raw_emb_hist: Tensor,
        act_emb_hist: Tensor,
        cond_add: Tensor | None = None,
    ) -> Tensor:
        """Run frozen LeWM predictor on history (B, T<=3, 192) -> next raw emb (B, 192)."""
        return self.forward_predictor_raw(raw_emb_hist, act_emb_hist, cond_add=cond_add)

    @torch.no_grad()
    def predict_next_whitened(
        self,
        raw_emb_hist: Tensor,
        act_emb_hist: Tensor,
        cond_add: Tensor | None = None,
    ) -> Tensor:
        return self.whiten(self.predict_next_raw(raw_emb_hist, act_emb_hist, cond_add=cond_add))


def load_frozen_lewm(
    weights_path: Path,
    config_path: Path,
    *,
    expected_weights_sha256: str = LEWM_WEIGHTS_SHA256,
    device: str | torch.device = "cpu",
    allow_unsafe_pickle_after_sha256: bool = True,
) -> nn.Module:
    """Verify SHA-256 and load frozen LeWM PushT checkpoint safely."""
    verify_sha256(weights_path, expected_weights_sha256)
    cfg = json.loads(config_path.read_text())

    payload: Any
    try:
        payload = torch.load(weights_path, map_location="cpu", weights_only=True)
    except Exception:
        if not allow_unsafe_pickle_after_sha256:
            raise
        _patch_transformers_vit_pickle_compat()
        payload = torch.load(weights_path, map_location="cpu", weights_only=False)

    if isinstance(payload, nn.Module):
        model = payload
    elif isinstance(payload, dict):
        state = payload.get("state_dict", payload.get("model", payload))
        model = _build_lewm_from_config(cfg)
        target_keys = set(model.state_dict().keys())
        remapped = {}
        for k, v in state.items():
            cand = _remap_legacy_vit_key(k)
            key = k if k in target_keys or cand not in target_keys else cand
            remapped[key] = v
        model.load_state_dict(remapped, strict=True)
    else:
        raise TypeError(f"Unexpected payload type in {weights_path}: {type(payload)}")

    _patch_loaded_model_compat(model)
    model = model.to(device).eval()
    model.requires_grad_(False)
    return model
