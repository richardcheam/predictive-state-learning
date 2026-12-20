"""Identical batched glycemic CEM/MPC planner across all Step A comparators."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import Tensor

from nig_cwm.simglucose.models import build_t1d_history_step
from nig_cwm.simglucose.sigreg_jepa import normalize_action_pair


@dataclass(frozen=True)
class GlycemicMPCConfig:
    horizon: int = 8  # 8 x 20 min = 160 min (captures subcutaneous insulin peak)
    dt_min: int = 20
    num_samples: int = 64
    topk: int = 12
    n_iters: int = 2
    max_insulin_u_per_min: float = 0.65
    target_bg: float = 122.0
    hypo_thresh: float = 92.0
    hyper_thresh: float = 175.0
    alpha_f1: float = 200.0
    f1_safe_cap: float = 0.12  # soft dose damping scale


class GlycemicMPCPlanner:
    """Risk-sensitive glycemic CEM planner operating solely on decoded g_hat(z_{t+1..t+H})."""

    def __init__(self, wrapper, cfg: GlycemicMPCConfig | None = None) -> None:
        self.wrapper = wrapper
        self.cfg = cfg or GlycemicMPCConfig()

    @torch.no_grad()
    def _rollout_risk(
        self,
        arm: str,
        adapter: Any,
        state_obj: Any,
        z_hist: Tensor,
        act_emb_hist: Tensor,
        act_norm_hist: Tensor,
        cand_ins: Tensor,
        meal_now_g: float,
        *,
        tau_ood: float | None = None,
    ) -> Tensor:
        """Roll out (S, H) insulin rate candidates and return asymmetric glycemic risk (S,)."""
        S, H = cand_ins.shape
        hs = self.wrapper.history_size
        device = z_hist.device

        # Step 0 includes known announced meal rate; future steps assume 0 future unannounced meals
        meals_rate = torch.zeros(S, H, device=device)
        meals_rate[:, 0] = float(max(0.0, meal_now_g)) / float(self.cfg.dt_min)
        act_pairs = torch.stack([cand_ins, meals_rate], dim=-1)  # (S, H, 2)
        cand_act_norm = normalize_action_pair(act_pairs)  # (S, H, 2)
        cand_act_emb = self.wrapper.action_encoder(act_pairs.reshape(S * H, 2)).reshape(S, H, -1)

        z_buf = [z_hist[0, i].unsqueeze(0).expand(S, -1) for i in range(z_hist.shape[1])]
        act_buf = [act_emb_hist[0, i].unsqueeze(0).expand(S, -1) for i in range(act_emb_hist.shape[1])]
        anorm_buf = [act_norm_hist[0, i].unsqueeze(0).expand(S, -1) for i in range(act_norm_hist.shape[1])]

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
                    if len(z_buf) >= 2 and len(act_buf) >= 1:
                        t_prev = min(hs, len(z_buf) - 1, len(act_buf))
                        prev_z = torch.stack(z_buf[-1 - t_prev : -1], dim=1)[:1]
                        prev_a = torch.stack(act_buf[-t_prev:], dim=1)[:1]
                        z_prev_nom = self.wrapper.predict_next_raw(prev_z, prev_a)
                        last_res = (z_buf[-1][:1] - z_prev_nom).expand(S, -1)
                    else:
                        last_res = torch.zeros(S, self.wrapper.embed_dim, device=device)
                    arm = "cwm"
        elif arm == "oracle":
            c_true = state_obj.expand(S, -1)
            e_oracle = adapter.cond_offset(c_true)

        f1_first = torch.zeros(S, device=device)
        pred_bgs = []
        for h in range(H):
            a_cur_norm = cand_act_norm[:, h]
            act_buf.append(cand_act_emb[:, h])
            t_use = min(hs, len(z_buf), len(act_buf))
            z_in = torch.stack(z_buf[-t_use:], dim=1)
            a_in = torch.stack(act_buf[-t_use:], dim=1)

            if arm == "nominal":
                next_z = self.wrapper.predict_next_raw(z_in, a_in)
            elif arm == "cwm":
                next_z = self.wrapper.predict_next_raw(z_in, a_in) + last_res
            elif arm == "lememoire":
                next_z = adapter.backbone.forward_raw(z_in, a_in, cond_add=e_hat)
            elif arm == "oracle":
                hf = build_t1d_history_step(z_buf, anorm_buf, a_cur_norm)
                next_z = adapter.backbone.forward_raw(z_in, a_in, cond_add=e_oracle) + adapter.head(hf, c_true)
            elif arm == "alpaca":
                z_base = adapter.backbone.forward_raw(z_in, a_in)
                hf = build_t1d_history_step(z_buf, anorm_buf, a_cur_norm)
                hn = adapter.norm(hf)
                B_h = adapter.basis_net(hn).view(S, adapter.z_dim, adapter.r)
                next_z = z_base + adapter.f_res(hn) + (B_h @ u_hat.unsqueeze(-1)).squeeze(-1)
            elif arm in ("nig_cwm", "nig_cwm_2f"):
                z_base = adapter.backbone.forward_raw(z_in, a_in)
                hf = build_t1d_history_step(z_buf, anorm_buf, a_cur_norm)
                if arm == "nig_cwm_2f" and h == 0:
                    _, f1_first, _ = adapter.counterfactual_certificate(
                        type(state_obj)(
                            u_hat=u_hat,
                            h=state_obj.h.expand(S, -1),
                            Lambda=state_obj.Lambda.expand(S, -1, -1),
                            nu=state_obj.nu.expand(S),
                            s=state_obj.s.expand(S),
                        ),
                        hf,
                        z_base,
                    )
                next_z = z_base + adapter.head(hf, u_hat)
            else:
                raise ValueError(f"Unknown arm: {arm}")

            z_buf.append(next_z)
            anorm_buf.append(a_cur_norm)
            pred_bgs.append(self.wrapper.decode_glucose(next_z))

        bg_traj = torch.stack(pred_bgs, dim=1)  # (S, H)
        target_err = 0.08 * (bg_traj - self.cfg.target_bg).pow(2)
        hypo_pen = 6.5 * torch.relu(self.cfg.hypo_thresh - bg_traj).pow(2)
        sev_hypo = 35.0 * torch.relu(78.0 - bg_traj).pow(2)
        hyper_pen = 0.55 * torch.relu(bg_traj - self.cfg.hyper_thresh).pow(2)
        end_target = 0.18 * (bg_traj[:, -1] - self.cfg.target_bg).pow(2)
        # Softer u0 penalty on meal steps so world-model MPC chooses bolus across [0, 0.65]; stronger maintenance penalty
        u0_weight = 80.0 if meal_now_g > 1.0 else 220.0
        u0_pen = u0_weight * cand_ins[:, 0].pow(2)
        u_maint_pen = 600.0 * cand_ins[:, 1:].pow(2).sum(dim=-1)
        risk = (target_err + hypo_pen + sev_hypo + hyper_pen).mean(dim=-1) + end_target + u0_pen + u_maint_pen

        if arm == "nig_cwm_2f":
            f1_clipped = f1_first.clamp(max=20.0)
            risk = risk + self.cfg.alpha_f1 * f1_clipped * (cand_ins[:, 0] / 0.20).clamp(min=0.0, max=4.0)
        return risk

    def plan_next_insulin(
        self,
        arm: str,
        adapter: Any,
        state_obj: Any,
        z_hist: Tensor,
        act_emb_hist: Tensor,
        act_norm_hist: Tensor,
        last_cgm_mgdl: float,
        meal_now_g: float,
        rng_seed: int,
        *,
        iob_u: float = 0.0,
        tau_ood: float | None = None,
    ) -> float:
        """Return safe bounded immediate insulin rate u_0 in U/min for the next 20-min step."""
        # OOD Factor 2 abstention guard for nig_cwm_2f: conservative basal fallback when F2 > tau_ood
        is_ood = False
        if arm == "nig_cwm_2f" and tau_ood is not None:
            f2_val = float((state_obj.s / (state_obj.nu - 2.0).clamp(min=1e-3)).item())
            if f2_val > tau_ood:
                is_ood = True

        if is_ood:
            if last_cgm_mgdl < 110.0:
                return 0.005
            if last_cgm_mgdl < 180.0:
                return 0.020
            return 0.032

        device = z_hist.device
        gen = torch.Generator(device=device).manual_seed(rng_seed)
        S, H = self.cfg.num_samples, self.cfg.horizon
        u_max = self.cfg.max_insulin_u_per_min
        # Inter-meal non-stacking cap identically across ALL comparators (from observable IOB history only)
        if meal_now_g <= 1.0:
            u0_max = 0.035 if iob_u >= 1.8 else 0.10
        else:
            u0_max = u_max

        # Clinical prior center: ~meal_now / (15 * 20) + ~basal 0.022 U/min (reduced when low)
        meal_bolus_prior = (meal_now_g / 14.0) / float(self.cfg.dt_min) if meal_now_g > 1.0 else 0.0
        corr_prior = max(0.0, (last_cgm_mgdl - 145.0) / 45.0) / float(self.cfg.dt_min) if (meal_now_g <= 1.0 and iob_u < 1.8) else 0.0
        base_r = 0.020 if last_cgm_mgdl >= 100.0 else (0.008 if last_cgm_mgdl >= 80.0 else 0.0)
        mean = torch.full((H,), base_r, device=device)
        mean[0] = float(np.clip(base_r + meal_bolus_prior + corr_prior, 0.0, u0_max))
        std = torch.full((H,), 0.015, device=device)
        std[0] = 0.14 if meal_now_g > 1.0 else 0.025

        for _ in range(self.cfg.n_iters):
            eps = torch.randn((S, H), generator=gen, device=device)
            samples = (mean.unsqueeze(0) + std.unsqueeze(0) * eps).clamp(0.0, u_max)
            samples[:, 0] = samples[:, 0].clamp(0.0, u0_max)
            samples[0] = mean.clamp(0.0, u_max)
            samples[0, 0] = min(float(samples[0, 0].item()), u0_max)
            if meal_now_g <= 1.0:
                samples[:, 1:] = samples[:, 1:].clamp(0.0, 0.04)
            costs = self._rollout_risk(
                arm, adapter, state_obj, z_hist, act_emb_hist, act_norm_hist, samples, meal_now_g, tau_ood=tau_ood
            )
            elite_idx = torch.topk(costs, k=self.cfg.topk, largest=False).indices
            elites = samples[elite_idx]
            mean = elites.mean(dim=0)
            std = elites.std(dim=0, unbiased=False).clamp(min=0.004)

        u_out = float(mean[0].clamp(0.0, u0_max).item())
        # Predictive Low-Glucose Suspend identically across all comparators
        if last_cgm_mgdl < 80.0:
            u_out = 0.0
        elif last_cgm_mgdl < 95.0:
            u_out = min(u_out, 0.008)
        return u_out
