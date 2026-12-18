"""Matched-capacity Stage A comparators for frozen 1D SIGReg-JEPA (simglucose T1D)."""

from __future__ import annotations

import copy

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.func import functional_call, jacfwd, vmap

from nig_cwm.baselines import ALPaCAState
from nig_cwm.model import FilterState

T1D_HISTORY_FEAT_DIM = 32 * 3 + 2 * 2  # 100: [z_k, dz1_k, dz2_k, a_k, a_{k-1}]


def build_t1d_history_seq(z_seq: Tensor, act_norm_seq: Tensor) -> Tensor:
    """Build 3-frame history features (B, T, 100) from z_seq (B, T+1, 32) and act_norm_seq (B, T, 2)."""
    t_steps = act_norm_seq.shape[1]
    z_k = z_seq[:, :t_steps]
    z_km1 = torch.cat([z_seq[:, :1], z_seq[:, : t_steps - 1]], dim=1)
    dz1 = z_k - z_km1
    dz2 = torch.cat([torch.zeros_like(dz1[:, :1]), dz1[:, : t_steps - 1]], dim=1)
    a_prev = torch.cat([torch.zeros_like(act_norm_seq[:, :1]), act_norm_seq[:, : t_steps - 1]], dim=1)
    return torch.cat([z_k, dz1, dz2, act_norm_seq, a_prev], dim=-1)


def build_t1d_history_step(z_buf: list[Tensor], a_norm_buf: list[Tensor], a_cur_norm: Tensor) -> Tensor:
    """Build single-step 3-frame history feature (B, 100)."""
    z_k = z_buf[-1]
    dz1 = (z_k - z_buf[-2]) if len(z_buf) >= 2 else torch.zeros_like(z_k)
    dz2 = (z_buf[-2] - z_buf[-3]) if len(z_buf) >= 3 else torch.zeros_like(z_k)
    a_prev = a_norm_buf[-1] if len(a_norm_buf) >= 1 else torch.zeros_like(a_cur_norm)
    return torch.cat([z_k, dz1, dz2, a_cur_norm, a_prev], dim=-1)


class _TrainableT1DBackbone(nn.Module):
    """Clone of P_0 predictor (strictly keeping encoder E, action_encoder, readout g_hat frozen)."""

    def __init__(self, wrapper) -> None:
        super().__init__()
        self.__dict__["wrapper"] = wrapper
        self.predictor = copy.deepcopy(wrapper.predictor)
        self.predictor.requires_grad_(True)
        self.predictor.eval()

    def train(self, mode: bool = True) -> _TrainableT1DBackbone:
        super().train(mode)
        return self

    def forward_raw(self, z_hist: Tensor, act_emb_hist: Tensor, cond_add: Tensor | None = None) -> Tensor:
        return self.predictor(z_hist, act_emb_hist, cond_add=cond_add)

    def forward_seq_raw(self, z_seq: Tensor, act_emb_seq: Tensor, cond_add: Tensor | None = None) -> Tensor:
        """Causal 1-step predictions (B, T, 32) across all steps 0..T-1."""
        bsz, t_steps, dim = z_seq.shape[0], act_emb_seq.shape[1], z_seq.shape[2]
        hs = max(1, self.wrapper.history_size)
        preds_pref = [
            self.forward_raw(z_seq[:, : k + 1], act_emb_seq[:, : k + 1], cond_add=cond_add)
            for k in range(min(hs - 1, t_steps))
        ]
        if t_steps <= hs - 1:
            return torch.stack(preds_pref, dim=1)
        n_win = t_steps - (hs - 1)
        win_z = torch.stack([z_seq[:, k + 1 - hs : k + 1] for k in range(hs - 1, t_steps)], dim=1).reshape(
            bsz * n_win, hs, dim
        )
        win_a = torch.stack([act_emb_seq[:, k + 1 - hs : k + 1] for k in range(hs - 1, t_steps)], dim=1).reshape(
            bsz * n_win, hs, dim
        )
        cond_flat = (
            cond_add.unsqueeze(1).expand(bsz, n_win, -1).reshape(bsz * n_win, -1) if cond_add is not None else None
        )
        preds_main = self.forward_raw(win_z, win_a, cond_add=cond_flat).reshape(bsz, n_win, dim)
        if not preds_pref:
            return preds_main
        return torch.cat([torch.stack(preds_pref, dim=1), preds_main], dim=1)


class NominalT1DAdapter(nn.Module):
    """Unadapted frozen P_0."""

    def __init__(self, wrapper) -> None:
        super().__init__()
        self.__dict__["wrapper"] = wrapper

    @torch.no_grad()
    def predict_next(self, z_hist: Tensor, act_emb_hist: Tensor) -> Tensor:
        return self.wrapper.predict_next_raw(z_hist, act_emb_hist)


class CWMT1DAdapter(nn.Module):
    """Additive residual transfer P_0(h_t, a') + (z_obs_{t+1} - P_0(h_t, a)) (arXiv:2611.24778)."""

    def __init__(self, wrapper) -> None:
        super().__init__()
        self.__dict__["wrapper"] = wrapper

    @torch.no_grad()
    def predict_next(self, z_hist: Tensor, act_emb_hist: Tensor, last_residual: Tensor) -> Tensor:
        return self.wrapper.predict_next_raw(z_hist, act_emb_hist) + last_residual


class LeMemoireT1DAdapter(nn.Module):
    """Unsupervised Appendix A (2611.38780) memory reader + adaptable P (frozen E)."""

    def __init__(self, wrapper, embed_dim: int = 32, hidden_dim: int = 128) -> None:
        super().__init__()
        self.__dict__["wrapper"] = wrapper
        self.backbone = _TrainableT1DBackbone(wrapper)
        self.embed_dim = embed_dim
        row_dim = 4 * embed_dim  # (z_i, a_emb_i, z_{i+1}, surprise_i)
        self.row_mlp = nn.Sequential(
            nn.Linear(row_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.attn_score = nn.Linear(hidden_dim, 1)
        self.e_empty = nn.Parameter(torch.zeros(hidden_dim))
        self.bottleneck = nn.Linear(hidden_dim, 16)
        self.cond_mlp = nn.Sequential(
            nn.Linear(16, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, embed_dim),
        )
        nn.init.zeros_(self.cond_mlp[-1].weight)
        nn.init.zeros_(self.cond_mlp[-1].bias)

    def backbone_parameters(self):
        return list(self.backbone.parameters())

    def head_parameters(self):
        bb_ids = {id(p) for p in self.backbone.parameters()}
        return [p for p in self.parameters() if id(p) not in bb_ids]

    def read_memory(self, mem_rows: Tensor | None, mem_mask: Tensor | None = None) -> Tensor:
        if mem_rows is None or mem_rows.shape[1] == 0:
            bsz = 1 if mem_rows is None else mem_rows.shape[0]
            pooled = self.e_empty.unsqueeze(0).expand(bsz, -1)
        else:
            feats = self.row_mlp(mem_rows)
            logits = self.attn_score(feats).squeeze(-1)
            if mem_mask is not None:
                valid_any = mem_mask.any(dim=-1, keepdim=True)
                masked = logits.masked_fill(~mem_mask, -1e9)
                weights = torch.softmax(masked, dim=-1)
                weights = torch.where(valid_any, weights, torch.zeros_like(weights))
                pooled_ne = (weights.unsqueeze(-1) * feats).sum(dim=1)
                pooled = torch.where(valid_any, pooled_ne, self.e_empty.unsqueeze(0))
            else:
                weights = torch.softmax(logits, dim=-1)
                pooled = (weights.unsqueeze(-1) * feats).sum(dim=1)
        return self.cond_mlp(self.bottleneck(pooled))

    def predict_next_raw(self, z_hist: Tensor, act_emb_hist: Tensor, e_hat: Tensor) -> Tensor:
        return self.backbone.forward_raw(z_hist, act_emb_hist, cond_add=e_hat)

    def rollout_loss(
        self,
        z_seq: Tensor,
        act_emb_seq: Tensor,
        mem_rows: Tensor,
        mem_mask: Tensor,
        t_start: int,
        rollout_steps: int = 5,
    ) -> Tensor:
        """Teacher-forced 1-step (masked query window) + 5-step rollout MSE."""
        e_hat = self.read_memory(mem_rows, mem_mask)
        hs = self.wrapper.history_size
        lo = max(0, t_start + 1 - hs)
        z_buf = list(z_seq[:, lo : t_start + 1].unbind(dim=1))
        tf_losses, roll_losses = [], []
        max_steps = min(rollout_steps, act_emb_seq.shape[1] - t_start)
        for s in range(max_steps):
            t = t_start + s
            act_lo = max(0, t + 1 - hs)
            act_h = act_emb_seq[:, act_lo : t + 1]
            tf_pred = self.predict_next_raw(z_seq[:, act_lo : t + 1], act_h, e_hat)
            tf_losses.append(F.mse_loss(tf_pred, z_seq[:, t + 1]))
            z_h = torch.stack(z_buf[-act_h.shape[1] :], dim=1)
            pred = self.predict_next_raw(z_h, act_h, e_hat)
            roll_losses.append(F.mse_loss(pred, z_seq[:, t + 1]))
            z_buf.append(pred)
        return 0.5 * (torch.stack(tf_losses).mean() + torch.stack(roll_losses).mean())


class _ResidualDeltaHeadT1D(nn.Module):
    """3-frame-history LayerNorm residual f_res(h) + u-gated nonlinear Delta_phi(h, u)."""

    def __init__(
        self,
        h_dim: int,
        z_dim: int,
        u_dim: int,
        hidden_dim: int,
        *,
        zero_init_delta: bool = False,
    ) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(h_dim)
        self.f_res = nn.Sequential(
            nn.Linear(h_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, z_dim),
        )
        nn.init.zeros_(self.f_res[-1].weight)
        nn.init.zeros_(self.f_res[-1].bias)

        in_u = h_dim + u_dim
        self.res_in = nn.Linear(in_u, hidden_dim)
        self.mode_gate = nn.Linear(in_u, hidden_dim)
        nn.init.zeros_(self.mode_gate.bias)  # non-saturated sigmoid(0) = 0.5
        self.res_mid = nn.Linear(hidden_dim + u_dim, hidden_dim)
        self.res_out = nn.Linear(hidden_dim, z_dim, bias=False)
        if zero_init_delta:
            nn.init.zeros_(self.res_out.weight)
        else:
            nn.init.normal_(self.res_out.weight, mean=0.0, std=1e-2)

    def nominal_res(self, h: Tensor) -> Tensor:
        return self.f_res(self.norm(h))

    def _delta_raw(self, h: Tensor, u: Tensor) -> Tensor:
        hn = self.norm(h)
        hu = torch.cat([hn, u], dim=-1)
        feat = F.silu(self.res_in(hu))
        gate = torch.sigmoid(self.mode_gate(hu))
        return self.res_out(gate * F.silu(self.res_mid(torch.cat([feat, u], dim=-1))))

    def delta(self, h: Tensor, u: Tensor) -> Tensor:
        return self._delta_raw(h, u) - self._delta_raw(h, torch.zeros_like(u))

    def forward(self, h: Tensor, u: Tensor, *, raw_delta: bool = False) -> Tensor:
        return self._delta_raw(h, u) if raw_delta else self.nominal_res(h) + self.delta(h, u)


class NIGCWMT1DAdapter(nn.Module):
    """P_0-anchored nonlinear NIG-CWM with O(r^3) discounted Student-t filter & Two-Factor certificate."""

    def __init__(
        self,
        wrapper,
        z_dim: int = 32,
        h_dim: int = T1D_HISTORY_FEAT_DIM,
        r: int = 8,
        hidden_dim: int = 114,
        beta: float = 0.95,
        nu_0: float | None = None,
        jitter: float = 1e-6,
    ) -> None:
        super().__init__()
        self.__dict__["wrapper"] = wrapper
        self.backbone = _TrainableT1DBackbone(wrapper)
        self.z_dim, self.h_dim, self.r, self.beta, self.jitter = z_dim, h_dim, r, beta, jitter
        self.nu_0 = float(z_dim + 2) if nu_0 is None else float(nu_0)
        self.head = _ResidualDeltaHeadT1D(h_dim, z_dim, r, hidden_dim, zero_init_delta=False)
        self.raw_gamma = nn.Parameter(torch.tensor(0.0))
        self.raw_s0 = nn.Parameter(torch.tensor(0.0))

    def backbone_parameters(self):
        return list(self.backbone.parameters())

    def head_parameters(self):
        bb_ids = {id(p) for p in self.backbone.parameters()}
        return [p for p in self.parameters() if id(p) not in bb_ids]

    @property
    def gamma(self) -> Tensor:
        return F.softplus(self.raw_gamma) + 1e-4

    @property
    def s_0(self) -> Tensor:
        return F.softplus(self.raw_s0) + 1e-4

    def init_state(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> FilterState:
        eye = torch.eye(self.r, device=device, dtype=dtype).expand(batch_size, -1, -1).clone()
        return FilterState(
            u_hat=torch.zeros(batch_size, self.r, device=device, dtype=dtype),
            h=torch.zeros(batch_size, self.r, device=device, dtype=dtype),
            Lambda=self.gamma.to(device=device, dtype=dtype) * eye,
            nu=torch.full((batch_size,), self.nu_0, device=device, dtype=dtype),
            s=self.s_0.to(device=device, dtype=dtype).expand(batch_size).clone(),
        )

    def _cholesky(self, mat: Tensor) -> Tensor:
        eye = torch.eye(self.r, device=mat.device, dtype=mat.dtype)
        return torch.linalg.cholesky(0.5 * (mat + mat.mT) + self.jitter * eye)

    def compute_jacobian(self, h_feat: Tensor, u: Tensor) -> Tensor:
        params = dict(self.head.named_parameters())
        fn = lambda hi, ui: functional_call(self.head, params, (hi, ui), {"raw_delta": True})
        return vmap(jacfwd(fn, argnums=1))(h_feat, u)

    def step(
        self,
        state: FilterState,
        h_feat: Tensor,
        z_base_next: Tensor,
        z_next: Tensor,
    ) -> tuple[FilterState, Tensor, dict[str, Tensor]]:
        eye = torch.eye(self.r, device=h_feat.device, dtype=h_feat.dtype)
        Lambda_tilde = self.beta * state.Lambda + (1.0 - self.beta) * self.gamma * eye
        L_tilde = self._cholesky(Lambda_tilde)
        u_tilde = torch.cholesky_solve((self.beta * state.h).unsqueeze(-1), L_tilde).squeeze(-1)
        pred_res = self.head(h_feat, u_tilde)
        e_k = (z_next - z_base_next) - pred_res
        J_k = self.compute_jacobian(h_feat, u_tilde)
        JtJ = J_k.mT @ J_k
        Lambda_k = Lambda_tilde + JtJ
        L_k = self._cholesky(Lambda_k)
        jt_e = (J_k.mT @ e_k.unsqueeze(-1)).squeeze(-1)
        h_k = self.beta * state.h + jt_e + (JtJ @ u_tilde.unsqueeze(-1)).squeeze(-1)
        inv_jt_e = torch.cholesky_solve(jt_e.unsqueeze(-1), L_k).squeeze(-1)
        u_hat_k = u_tilde + inv_jt_e
        q_k = (e_k.pow(2).sum(dim=-1) - (jt_e * inv_jt_e).sum(dim=-1)).clamp(min=0.0)
        nu_k = self.beta * state.nu + self.z_dim
        s_k = self.beta * state.s + q_k
        sigma_hat_sq = s_k / (nu_k - 2.0).clamp(min=1e-3)
        logdet_diff = 2.0 * (
            L_k.diagonal(dim1=-2, dim2=-1).log().sum(-1) - L_tilde.diagonal(dim1=-2, dim2=-1).log().sum(-1)
        )
        step_loss = 0.5 * (
            logdet_diff + self.z_dim * state.s.log() + (state.nu + self.z_dim) * torch.log1p(q_k / state.s)
        )
        new_state = FilterState(u_hat=u_hat_k, h=h_k, Lambda=Lambda_k, nu=nu_k, s=s_k)
        return new_state, step_loss, {"q_k": q_k, "sigma_hat_sq": sigma_hat_sq, "j_norm": J_k.norm(dim=(-2, -1))}

    def forward_sequence(
        self,
        z_seq: Tensor,
        h_seq: Tensor,
        z_base_seq: Tensor | None = None,
        *,
        act_emb_seq: Tensor | None = None,
    ) -> tuple[Tensor, FilterState, dict[str, Tensor]]:
        if z_base_seq is None:
            if act_emb_seq is None:
                raise ValueError("Provide z_base_seq or act_emb_seq.")
            z_base_seq = self.backbone.forward_seq_raw(z_seq, act_emb_seq)
        state = self.init_state(z_seq.shape[0], z_seq.device, z_seq.dtype)
        losses, sigmas, j_norms = [], [], []
        for k in range(h_seq.shape[1]):
            state, step_loss, info = self.step(state, h_seq[:, k], z_base_seq[:, k], z_seq[:, k + 1])
            losses.append(step_loss)
            sigmas.append(info["sigma_hat_sq"])
            j_norms.append(info["j_norm"])
        return (
            torch.stack(losses, dim=1).sum(dim=1).mean(),
            state,
            {"sigma_hat_sq": torch.stack(sigmas, dim=1), "j_norm": torch.stack(j_norms, dim=1)},
        )

    def forward_sequence_with_rollout(
        self,
        z_seq: Tensor,
        act_emb_seq: Tensor,
        act_norm_seq: Tensor,
        h_seq: Tensor,
        t_start: int,
        rollout_steps: int = 5,
    ) -> tuple[Tensor, FilterState, dict[str, Tensor]]:
        """Jointly optimize normalized L_NIG-EB (1-step prequential) + causal 5-step rollout MSE."""
        z_base_seq = self.backbone.forward_seq_raw(z_seq, act_emb_seq)
        state = self.init_state(z_seq.shape[0], z_seq.device, z_seq.dtype)
        losses, sigmas, j_norms = [], [], []
        state_tstart: FilterState | None = None
        t_steps = h_seq.shape[1]
        for k in range(t_steps):
            if k == t_start:
                state_tstart = state
            state, step_loss, info = self.step(state, h_seq[:, k], z_base_seq[:, k], z_seq[:, k + 1])
            losses.append(step_loss)
            sigmas.append(info["sigma_hat_sq"])
            j_norms.append(info["j_norm"])
        if state_tstart is None:
            state_tstart = state

        hs = self.wrapper.history_size
        z_buf = list(z_seq[:, : t_start + 1].unbind(dim=1))
        a_buf = list(act_norm_seq[:, :t_start].unbind(dim=1))
        roll_losses = []
        max_steps = min(rollout_steps, t_steps - t_start)
        for s in range(max_steps):
            t = t_start + s
            act_lo = max(0, t + 1 - hs)
            act_h = act_emb_seq[:, act_lo : t + 1]
            z_h = torch.stack(z_buf[-act_h.shape[1] :], dim=1)
            a_cur = act_norm_seq[:, t]
            h_cur = build_t1d_history_step(z_buf, a_buf, a_cur)
            base_pred = self.backbone.forward_raw(z_h, act_h)
            pred = base_pred + self.head(h_cur, state_tstart.u_hat)
            roll_losses.append(F.mse_loss(pred, z_seq[:, t + 1]))
            z_buf.append(pred)
            a_buf.append(a_cur)

        eb_loss = torch.stack(losses, dim=1).sum(dim=1).mean() / max(1, t_steps * self.z_dim)
        roll_loss = torch.stack(roll_losses).mean() if roll_losses else torch.zeros_like(eb_loss)
        return (
            eb_loss + 0.5 * roll_loss,
            state,
            {"sigma_hat_sq": torch.stack(sigmas, dim=1), "j_norm": torch.stack(j_norms, dim=1)},
        )

    def counterfactual_certificate(
        self,
        state: FilterState,
        h_feat: Tensor,
        z_base_next: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        z_cf = z_base_next + self.head(h_feat, state.u_hat)
        J_ap = self.compute_jacobian(h_feat, state.u_hat)
        L_k = self._cholesky(state.Lambda)
        V = torch.linalg.solve_triangular(L_k, J_ap.mT, upper=False)
        F1 = V.pow(2).sum(dim=(-2, -1))
        F2 = state.s / (state.nu - 2.0).clamp(min=1e-3)
        return z_cf, F1, F2


class ALPaCAT1DAdapter(nn.Module):
    """Parameter-matched ALPaCA-JEPA + Forgetting (linear in u) with adaptable P."""

    def __init__(
        self,
        wrapper,
        z_dim: int = 32,
        h_dim: int = T1D_HISTORY_FEAT_DIM,
        r: int = 8,
        hidden_dim: int = 118,
        beta: float = 0.95,
        jitter: float = 1e-6,
    ) -> None:
        super().__init__()
        self.__dict__["wrapper"] = wrapper
        self.backbone = _TrainableT1DBackbone(wrapper)
        self.z_dim, self.h_dim, self.r, self.beta, self.jitter = z_dim, h_dim, r, beta, jitter
        self.norm = nn.LayerNorm(h_dim)
        self.f_res = nn.Sequential(
            nn.Linear(h_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, z_dim),
        )
        nn.init.zeros_(self.f_res[-1].weight)
        nn.init.zeros_(self.f_res[-1].bias)
        self.basis_net = nn.Sequential(
            nn.Linear(h_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, z_dim * r),
        )
        self.raw_gamma = nn.Parameter(torch.tensor(0.0))
        self.raw_sigma_sq = nn.Parameter(torch.tensor(-3.8))

    def backbone_parameters(self):
        return list(self.backbone.parameters())

    def head_parameters(self):
        bb_ids = {id(p) for p in self.backbone.parameters()}
        return [p for p in self.parameters() if id(p) not in bb_ids]

    @property
    def gamma(self) -> Tensor:
        return F.softplus(self.raw_gamma) + 1e-4

    @property
    def sigma_sq(self) -> Tensor:
        return F.softplus(self.raw_sigma_sq) + 1e-4

    def init_state(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> ALPaCAState:
        eye = torch.eye(self.r, device=device, dtype=dtype).expand(batch_size, -1, -1).clone()
        return ALPaCAState(
            u_hat=torch.zeros(batch_size, self.r, device=device, dtype=dtype),
            h=torch.zeros(batch_size, self.r, device=device, dtype=dtype),
            Lambda=self.gamma.to(device=device, dtype=dtype) * eye,
        )

    def _cholesky(self, mat: Tensor) -> Tensor:
        eye = torch.eye(self.r, device=mat.device, dtype=mat.dtype)
        return torch.linalg.cholesky(0.5 * (mat + mat.mT) + self.jitter * eye)

    def step(
        self,
        state: ALPaCAState,
        h_feat: Tensor,
        z_base_next: Tensor,
        z_next: Tensor,
    ) -> tuple[ALPaCAState, Tensor]:
        eye = torch.eye(self.r, device=h_feat.device, dtype=h_feat.dtype)
        Lambda_tilde = self.beta * state.Lambda + (1.0 - self.beta) * self.gamma * eye
        L_tilde = self._cholesky(Lambda_tilde)
        u_tilde = torch.cholesky_solve((self.beta * state.h).unsqueeze(-1), L_tilde).squeeze(-1)
        hn = self.norm(h_feat)
        B_k = self.basis_net(hn).view(*h_feat.shape[:-1], self.z_dim, self.r)
        f_r = self.f_res(hn)
        e_k = (z_next - z_base_next) - (f_r + (B_k @ u_tilde.unsqueeze(-1)).squeeze(-1))
        BtB = B_k.mT @ B_k
        Lambda_k = Lambda_tilde + BtB
        L_k = self._cholesky(Lambda_k)
        bt_e = (B_k.mT @ e_k.unsqueeze(-1)).squeeze(-1)
        h_k = self.beta * state.h + bt_e + (BtB @ u_tilde.unsqueeze(-1)).squeeze(-1)
        inv_bt_e = torch.cholesky_solve(bt_e.unsqueeze(-1), L_k).squeeze(-1)
        u_hat_k = u_tilde + inv_bt_e
        q_k = (e_k.pow(2).sum(dim=-1) - (bt_e * inv_bt_e).sum(dim=-1)).clamp(min=0.0)
        logdet_diff = 2.0 * (
            L_k.diagonal(dim1=-2, dim2=-1).log().sum(-1) - L_tilde.diagonal(dim1=-2, dim2=-1).log().sum(-1)
        )
        step_loss = 0.5 * (logdet_diff + self.z_dim * self.sigma_sq.log() + q_k / self.sigma_sq)
        return ALPaCAState(u_hat=u_hat_k, h=h_k, Lambda=Lambda_k), step_loss

    def forward_sequence(
        self,
        z_seq: Tensor,
        h_seq: Tensor,
        z_base_seq: Tensor | None = None,
        *,
        act_emb_seq: Tensor | None = None,
    ) -> tuple[Tensor, ALPaCAState]:
        if z_base_seq is None:
            if act_emb_seq is None:
                raise ValueError("Provide z_base_seq or act_emb_seq.")
            z_base_seq = self.backbone.forward_seq_raw(z_seq, act_emb_seq)
        state = self.init_state(z_seq.shape[0], z_seq.device, z_seq.dtype)
        losses = []
        for k in range(h_seq.shape[1]):
            state, step_loss = self.step(state, h_seq[:, k], z_base_seq[:, k], z_seq[:, k + 1])
            losses.append(step_loss)
        return torch.stack(losses, dim=1).sum(dim=1).mean(), state

    def forward_sequence_with_rollout(
        self,
        z_seq: Tensor,
        act_emb_seq: Tensor,
        act_norm_seq: Tensor,
        h_seq: Tensor,
        t_start: int,
        rollout_steps: int = 5,
    ) -> tuple[Tensor, ALPaCAState]:
        z_base_seq = self.backbone.forward_seq_raw(z_seq, act_emb_seq)
        state = self.init_state(z_seq.shape[0], z_seq.device, z_seq.dtype)
        losses = []
        state_tstart: ALPaCAState | None = None
        t_steps = h_seq.shape[1]
        for k in range(t_steps):
            if k == t_start:
                state_tstart = state
            state, step_loss = self.step(state, h_seq[:, k], z_base_seq[:, k], z_seq[:, k + 1])
            losses.append(step_loss)
        if state_tstart is None:
            state_tstart = state

        hs = self.wrapper.history_size
        z_buf = list(z_seq[:, : t_start + 1].unbind(dim=1))
        a_buf = list(act_norm_seq[:, :t_start].unbind(dim=1))
        roll_losses = []
        max_steps = min(rollout_steps, t_steps - t_start)
        for s in range(max_steps):
            t = t_start + s
            act_lo = max(0, t + 1 - hs)
            act_h = act_emb_seq[:, act_lo : t + 1]
            z_h = torch.stack(z_buf[-act_h.shape[1] :], dim=1)
            a_cur = act_norm_seq[:, t]
            h_cur = build_t1d_history_step(z_buf, a_buf, a_cur)
            base_pred = self.backbone.forward_raw(z_h, act_h)
            hn = self.norm(h_cur)
            B_h = self.basis_net(hn).view(h_cur.shape[0], self.z_dim, self.r)
            pred = base_pred + self.f_res(hn) + (B_h @ state_tstart.u_hat.unsqueeze(-1)).squeeze(-1)
            roll_losses.append(F.mse_loss(pred, z_seq[:, t + 1]))
            z_buf.append(pred)
            a_buf.append(a_cur)

        eb_loss = torch.stack(losses, dim=1).sum(dim=1).mean() / max(1, t_steps * self.z_dim)
        roll_loss = torch.stack(roll_losses).mean() if roll_losses else torch.zeros_like(eb_loss)
        return eb_loss + 0.5 * roll_loss, state

    def counterfactual_certificate(
        self,
        state: ALPaCAState,
        h_feat: Tensor,
        z_base_next: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        hn = self.norm(h_feat)
        B_ap = self.basis_net(hn).view(*h_feat.shape[:-1], self.z_dim, self.r)
        f_r = self.f_res(hn)
        z_cf = z_base_next + f_r + (B_ap @ state.u_hat.unsqueeze(-1)).squeeze(-1)
        L_k = self._cholesky(state.Lambda)
        V = torch.linalg.solve_triangular(L_k, B_ap.mT, upper=False)
        F1 = V.pow(2).sum(dim=(-2, -1))
        F2 = self.sigma_sq.expand(h_feat.shape[0])
        return z_cf, F1, F2


class OracleT1DAdapter(nn.Module):
    """Privileged P_0-anchored Oracle conditioned on 10-D ground-truth physiology (zero-init at P_0)."""

    def __init__(
        self,
        wrapper,
        z_dim: int = 32,
        h_dim: int = T1D_HISTORY_FEAT_DIM,
        c_dim: int = 10,
        hidden_dim: int = 102,
    ) -> None:
        super().__init__()
        self.__dict__["wrapper"] = wrapper
        self.backbone = _TrainableT1DBackbone(wrapper)
        self.cond_mlp = nn.Sequential(
            nn.Linear(c_dim, 64),
            nn.SiLU(),
            nn.Linear(64, 64),
            nn.SiLU(),
            nn.Linear(64, z_dim),
        )
        nn.init.zeros_(self.cond_mlp[-1].weight)
        nn.init.zeros_(self.cond_mlp[-1].bias)
        self.head = _ResidualDeltaHeadT1D(h_dim, z_dim, c_dim, hidden_dim, zero_init_delta=True)

    def backbone_parameters(self):
        return list(self.backbone.parameters())

    def head_parameters(self):
        bb_ids = {id(p) for p in self.backbone.parameters()}
        return [p for p in self.parameters() if id(p) not in bb_ids]

    def cond_offset(self, c_true: Tensor) -> Tensor:
        return self.cond_mlp(c_true)

    def predict_next_raw(
        self,
        z_hist: Tensor,
        act_emb_hist: Tensor,
        h_feat: Tensor,
        c_true: Tensor,
        *,
        cond_add: Tensor | None = None,
    ) -> Tensor:
        e_c = self.cond_offset(c_true) if cond_add is None else cond_add
        z_base = self.backbone.forward_raw(z_hist, act_emb_hist, cond_add=e_c)
        return z_base + self.head(h_feat, c_true)

    def combined_loss(
        self,
        z_seq: Tensor,
        act_emb_seq: Tensor,
        act_norm_seq: Tensor,
        h_seq: Tensor,
        c_true: Tensor,
        t_start: int,
        rollout_steps: int = 5,
    ) -> tuple[Tensor, Tensor, Tensor]:
        e_c = self.cond_offset(c_true)
        pred_1 = self.backbone.forward_seq_raw(z_seq, act_emb_seq, cond_add=e_c)
        c_exp = c_true.unsqueeze(1).expand(-1, h_seq.shape[1], -1)
        pred_1 = pred_1 + self.head(h_seq, c_exp)
        loss_1 = F.mse_loss(pred_1, z_seq[:, 1:])

        hs = self.wrapper.history_size
        z_buf = list(z_seq[:, : t_start + 1].unbind(dim=1))
        a_buf = list(act_norm_seq[:, :t_start].unbind(dim=1))
        roll_losses = []
        max_steps = min(rollout_steps, act_emb_seq.shape[1] - t_start)
        for s in range(max_steps):
            t = t_start + s
            act_lo = max(0, t + 1 - hs)
            act_h = act_emb_seq[:, act_lo : t + 1]
            z_h = torch.stack(z_buf[-act_h.shape[1] :], dim=1)
            a_cur = act_norm_seq[:, t]
            h_cur = build_t1d_history_step(z_buf, a_buf, a_cur)
            pred = self.predict_next_raw(z_h, act_h, h_cur, c_true, cond_add=e_c)
            roll_losses.append(F.mse_loss(pred, z_seq[:, t + 1]))
            z_buf.append(pred)
            a_buf.append(a_cur)
        loss_roll = torch.stack(roll_losses).mean()
        return 0.5 * (loss_1 + loss_roll), loss_1, loss_roll
