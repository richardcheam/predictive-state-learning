"""Unified batched GPU/CPU CEM planner for all Stage 1 comparators."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import Tensor

from nig_cwm.stage1.models import (
    ALPaCAJEPAAdapter,
    CWMAdapter,
    LeMemoireAdapter,
    NIGCWMJEPAAdapter,
    NominalLeWMAdapter,
    OracleJEPAAdapter,
    build_history_features_step,
)


@dataclass(frozen=True)
class CEMConfig:
    horizon: int = 5
    action_block: int = 5
    num_samples: int = 300
    topk: int = 30
    n_steps: int = 30
    var_scale: float = 1.0
    lambda_f1: float = 0.05
    ood_damping: float = 0.35


class UnifiedCEMPlanner:
    """Identical CEM action optimizer across Nominal, CWM, ALPaCA, LeMemoire, NIG-CWM, and Oracle."""

    def __init__(self, wrapper, cfg: CEMConfig | None = None) -> None:
        self.wrapper = wrapper
        self.cfg = cfg or CEMConfig()
        self.last_plan_stats: dict[str, float] = {}

    @torch.no_grad()
    def _rollout_cost(
        self,
        arm: str,
        adapter: Any,
        state_obj: Any,
        raw_hist: Tensor,
        act_emb_hist: Tensor,
        a_sc_hist: Tensor,
        raw_goal: Tensor,
        cand_scaled_actions: Tensor,
        *,
        tau_ood: float | None = None,
    ) -> Tensor:
        """Roll out (S, H, 10) standardized actions and return terminal raw-embedding cost (S,)."""
        S, H, _ = cand_scaled_actions.shape
        hs = self.wrapper.history_size
        device = raw_hist.device

        # Encode all candidate standardized action blocks once: (S, H, 192)
        cand_act_emb = self.wrapper.encode_scaled_action_block(
            cand_scaled_actions.reshape(S * H, -1)
        ).reshape(S, H, -1)
        cand_scaled_10d = cand_scaled_actions

        # History buffers expanded across S samples
        # raw_hist: (1, T_hist, 192), act_emb_hist: (1, T_hist-1, 192), a_sc_hist: (1, T_hist-1, 10)
        emb_buf = [raw_hist[0, i].unsqueeze(0).expand(S, -1) for i in range(raw_hist.shape[1])]
        act_buf = [act_emb_hist[0, i].unsqueeze(0).expand(S, -1) for i in range(act_emb_hist.shape[1])]
        a_sc_buf = [a_sc_hist[0, i].unsqueeze(0).expand(S, -1) for i in range(a_sc_hist.shape[1])]

        if arm == "lememoire":
            mem_rows, mem_mask = state_obj
            e_hat = adapter.read_memory(mem_rows, mem_mask).expand(S, -1)
        elif arm == "cwm":
            last_res = state_obj.expand(S, -1)
        elif arm in ("alpaca", "nig_cwm", "nig_cwm_2f"):
            u_hat = state_obj.u_hat.expand(S, -1)
            if arm == "nig_cwm_2f" and tau_ood is not None:
                f2_val = float((state_obj.s / (state_obj.nu - 2.0).clamp(min=1e-3)).item())
                if f2_val > tau_ood:
                    # OOD misspecification abstention: conservative raw-space CWM fallback
                    if len(emb_buf) >= 2 and len(act_buf) >= 1:
                        t_prev = min(hs, len(emb_buf) - 1, len(act_buf))
                        prev_raw_in = torch.stack(emb_buf[-1 - t_prev : -1], dim=1)[:1]
                        prev_act_in = torch.stack(act_buf[-t_prev:], dim=1)[:1]
                        raw_prev_nom = self.wrapper.predict_next_raw(prev_raw_in, prev_act_in)
                        raw_obs_last = emb_buf[-1][:1]
                        last_res = (raw_obs_last - raw_prev_nom).expand(S, -1)
                    else:
                        last_res = torch.zeros(S, self.wrapper.embed_dim, device=device)
                    arm = "cwm"
        elif arm == "oracle":
            c_true = state_obj.expand(S, -1)
            e_oracle = adapter.cond_offset(c_true)

        f1_first_step = torch.zeros(S, device=device)
        for h in range(H):
            a_cur = cand_scaled_10d[:, h]
            act_buf.append(cand_act_emb[:, h])
            t_use = min(hs, len(emb_buf), len(act_buf))
            raw_in = torch.stack(emb_buf[-t_use:], dim=1)
            act_in = torch.stack(act_buf[-t_use:], dim=1)

            if arm == "nominal":
                next_raw = self.wrapper.predict_next_raw(raw_in, act_in)
            elif arm == "cwm":
                next_raw = self.wrapper.predict_next_raw(raw_in, act_in) + last_res
            elif arm == "lememoire":
                next_raw = adapter.backbone.forward_raw(raw_in, act_in, cond_add=e_hat)
            elif arm == "oracle":
                h_feat = build_history_features_step(emb_buf, a_sc_buf, a_cur)
                next_raw = adapter.backbone.forward_raw(raw_in, act_in, cond_add=e_oracle) + adapter.head(h_feat, c_true)
            elif arm == "alpaca":
                raw_base = adapter.backbone.forward_raw(raw_in, act_in)
                h_feat = build_history_features_step(emb_buf, a_sc_buf, a_cur)
                hn = adapter.norm(h_feat)
                B_h = adapter.basis_net(hn).view(S, adapter.z_dim, adapter.r)
                next_raw = raw_base + adapter.f_res(hn) + (B_h @ u_hat.unsqueeze(-1)).squeeze(-1)
            elif arm in ("nig_cwm", "nig_cwm_2f"):
                raw_base = adapter.backbone.forward_raw(raw_in, act_in)
                h_feat = build_history_features_step(emb_buf, a_sc_buf, a_cur)
                if arm == "nig_cwm_2f" and h == 0:
                    _, f1_first_step, _ = adapter.counterfactual_certificate(
                        type(state_obj)(
                            u_hat=u_hat,
                            h=state_obj.h.expand(S, -1),
                            Lambda=state_obj.Lambda.expand(S, -1, -1),
                            nu=state_obj.nu.expand(S),
                            s=state_obj.s.expand(S),
                        ),
                        h_feat,
                        raw_base,
                    )
                next_raw = raw_base + adapter.head(h_feat, u_hat)
            else:
                raise ValueError(f"Unknown arm: {arm}")
            emb_buf.append(next_raw)
            a_sc_buf.append(a_cur)

        cost = (emb_buf[-1] - raw_goal).pow(2).sum(dim=-1)
        if arm == "nig_cwm_2f":
            f1_norm = f1_first_step / f1_first_step.mean().clamp(min=1e-6)
            cost = cost + self.cfg.lambda_f1 * cost.detach().mean().clamp(min=1e-4) * f1_norm
        return cost

    def plan_sequence(
        self,
        arm: str,
        adapter: Any,
        state_obj: Any,
        raw_hist: Tensor,
        act_emb_hist: Tensor,
        a_sc_hist: Tensor,
        raw_goal: Tensor,
        rng_seed: int,
        *,
        tau_ood: float | None = None,
        init_mean: Tensor | None = None,
    ) -> tuple[np.ndarray, Tensor]:
        """Optimize H-block standardized action sequence via CEM and return (raw_blocks (H, 5, 2), scaled_mean (H, 10))."""
        device = raw_hist.device
        gen = torch.Generator(device=device).manual_seed(rng_seed)
        H = self.cfg.horizon
        A_dim = self.cfg.action_block * 2
        S = self.cfg.num_samples

        # OOD conservative action-magnitude damping if Factor 2 exceeds tau_ood
        is_ood_fallback = False
        if arm == "nig_cwm_2f" and tau_ood is not None:
            f2_val = float((state_obj.s / (state_obj.nu - 2.0).clamp(min=1e-3)).item())
            if f2_val > tau_ood:
                is_ood_fallback = True

        mean = torch.zeros(H, A_dim, device=device)
        if init_mean is not None and init_mean.numel() > 0:
            prefix = init_mean[:H].to(device=device, dtype=torch.float32)
            mean[: prefix.shape[0]] = prefix
        std = torch.full((H, A_dim), self.cfg.var_scale, device=device)

        init_best_cost = float("nan")
        final_best_cost = float("nan")
        for step_idx in range(self.cfg.n_steps):
            eps = torch.randn((S, H, A_dim), generator=gen, device=device)
            samples = mean.unsqueeze(0) + std.unsqueeze(0) * eps
            samples[0] = mean
            costs = self._rollout_cost(
                arm, adapter, state_obj, raw_hist, act_emb_hist, a_sc_hist, raw_goal, samples, tau_ood=tau_ood
            )
            best_now = float(costs.min().item())
            if step_idx == 0:
                init_best_cost = best_now
            final_best_cost = best_now
            elite_idx = torch.topk(costs, k=self.cfg.topk, largest=False).indices
            elites = samples[elite_idx]
            mean = elites.mean(dim=0)
            std = elites.std(dim=0, unbiased=False).clamp(min=1e-4)

        self.last_plan_stats = {"init_cost": init_best_cost, "final_cost": final_best_cost}
        raw_blocks = self.wrapper.inverse_scale_action_block(mean).reshape(H, self.cfg.action_block, 2)
        if is_ood_fallback:
            raw_blocks = raw_blocks * self.cfg.ood_damping
        return raw_blocks.clamp(-1.0, 1.0).detach().cpu().numpy(), mean.detach()

    def plan_next_block(
        self,
        arm: str,
        adapter: Any,
        state_obj: Any,
        raw_hist: Tensor,
        act_emb_hist: Tensor,
        a_sc_hist: Tensor,
        raw_goal: Tensor,
        rng_seed: int,
        *,
        tau_ood: float | None = None,
        init_mean: Tensor | None = None,
    ) -> np.ndarray:
        """Optimize H-block standardized action sequence via CEM and return first raw block (5, 2)."""
        raw_blocks, _ = self.plan_sequence(
            arm,
            adapter,
            state_obj,
            raw_hist,
            act_emb_hist,
            a_sc_hist,
            raw_goal,
            rng_seed,
            tau_ood=tau_ood,
            init_mean=init_mean,
        )
        return raw_blocks[0]
