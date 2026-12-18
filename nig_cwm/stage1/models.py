"""Stage 1 matched-capacity JEPA residual adapters, LeMemoire reader, ALPaCA, NIG-CWM, and Oracle."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.func import functional_call, jacfwd, vmap

from nig_cwm.baselines import ALPaCAState
from nig_cwm.model import FilterState

HISTORY_FEAT_DIM = 192 * 3 + 10 * 2  # 596: [raw_k, dz1_k, dz2_k, a_k, a_{k-1}]


def build_history_features_seq(raw_seq: Tensor, a_scaled_seq: Tensor) -> Tensor:
    """Build 3-frame velocity/history features (B, T, 596) from raw_seq (B, T+1, 192) & a_scaled_seq (B, T, 10)."""
    t_steps = a_scaled_seq.shape[1]
    raw_k = raw_seq[:, :t_steps]
    raw_km1 = torch.cat([raw_seq[:, :1], raw_seq[:, : t_steps - 1]], dim=1)
    dz1 = raw_k - raw_km1
    dz2 = torch.cat([torch.zeros_like(dz1[:, :1]), dz1[:, : t_steps - 1]], dim=1)
    a_prev = torch.cat([torch.zeros_like(a_scaled_seq[:, :1]), a_scaled_seq[:, : t_steps - 1]], dim=1)
    return torch.cat([raw_k, dz1, dz2, a_scaled_seq, a_prev], dim=-1)


def build_history_features_step(emb_buf: list[Tensor], a_sc_buf: list[Tensor], a_cur: Tensor) -> Tensor:
    """Build single-step 3-frame history features (B, 596) from rollout/online buffers."""
    raw_k = emb_buf[-1]
    dz1 = (raw_k - emb_buf[-2]) if len(emb_buf) >= 2 else torch.zeros_like(raw_k)
    dz2 = (emb_buf[-2] - emb_buf[-3]) if len(emb_buf) >= 3 else torch.zeros_like(raw_k)
    a_prev = a_sc_buf[-1] if len(a_sc_buf) >= 1 else torch.zeros_like(a_cur)
    return torch.cat([raw_k, dz1, dz2, a_cur, a_prev], dim=-1)


class NominalLeWMAdapter(nn.Module):
    """Unadapted frozen LeWM predictor in native raw embedding space."""

    def __init__(self, wrapper) -> None:
        super().__init__()
        self.__dict__["wrapper"] = wrapper

    @torch.no_grad()
    def predict_next(self, raw_emb_hist: Tensor, act_emb_hist: Tensor) -> Tensor:
        return self.wrapper.predict_next_raw(raw_emb_hist, act_emb_hist)


class CWMAdapter(nn.Module):
    """Counterfactual World Model (arXiv:2611.24778) additive residual transfer in raw space."""

    def __init__(self, wrapper) -> None:
        super().__init__()
        self.__dict__["wrapper"] = wrapper

    @torch.no_grad()
    def compute_residual(self, raw_obs: Tensor, raw_nom: Tensor) -> Tensor:
        return raw_obs - raw_nom

    @torch.no_grad()
    def predict_next(self, raw_emb_hist: Tensor, act_emb_hist: Tensor, last_residual: Tensor) -> Tensor:
        raw_nom = self.wrapper.predict_next_raw(raw_emb_hist, act_emb_hist)
        return raw_nom + last_residual


class LeMemoireAdapter(nn.Module):
    """Exact Appendix A (arXiv:2611.38780v1) unsupervised memory reader for LeWM PushT."""

    def __init__(self, wrapper, embed_dim: int = 192) -> None:
        super().__init__()
        self.__dict__["wrapper"] = wrapper
        self.embed_dim = embed_dim
        row_dim = 4 * embed_dim  # (raw_i, a_emb_i, raw_{i+1}, surprise_i)
        self.row_mlp = nn.Sequential(
            nn.Linear(row_dim, 256),
            nn.SiLU(),
            nn.Linear(256, 256),
            nn.SiLU(),
        )
        self.attn_score = nn.Linear(256, 1)
        self.e_empty = nn.Parameter(torch.zeros(256))
        self.bottleneck = nn.Linear(256, 16)
        self.cond_mlp = nn.Sequential(
            nn.Linear(16, 256),
            nn.SiLU(),
            nn.Linear(256, 256),
            nn.SiLU(),
            nn.Linear(256, embed_dim),
        )
        # Appendix A: zero-initialized conditioning output so model starts at default P_0
        nn.init.zeros_(self.cond_mlp[-1].weight)
        nn.init.zeros_(self.cond_mlp[-1].bias)

    def read_memory(self, mem_rows: Tensor | None, mem_mask: Tensor | None = None) -> Tensor:
        """Compute conditioning offset e_hat (B, 192) from memory rows (B, M, 768)."""
        if mem_rows is None or mem_rows.shape[1] == 0:
            batch = 1 if mem_rows is None else mem_rows.shape[0]
            pooled = self.e_empty.unsqueeze(0).expand(batch, -1)
        else:
            feats = self.row_mlp(mem_rows)  # (B, M, 256)
            logits = self.attn_score(feats).squeeze(-1)  # (B, M)
            if mem_mask is not None:
                valid_any = mem_mask.any(dim=-1, keepdim=True)
                masked_logits = logits.masked_fill(~mem_mask, -1e9)
                weights = torch.softmax(masked_logits, dim=-1)
                weights = torch.where(valid_any, weights, torch.zeros_like(weights))
                pooled_nonempty = (weights.unsqueeze(-1) * feats).sum(dim=1)
                pooled = torch.where(valid_any, pooled_nonempty, self.e_empty.unsqueeze(0))
            else:
                weights = torch.softmax(logits, dim=-1)
                pooled = (weights.unsqueeze(-1) * feats).sum(dim=1)
        return self.cond_mlp(self.bottleneck(pooled))

    def predict_next_raw(self, raw_emb_hist: Tensor, act_emb_hist: Tensor, e_hat: Tensor) -> Tensor:
        return self.wrapper.forward_predictor_raw(raw_emb_hist, act_emb_hist, cond_add=e_hat)

    def rollout_loss(
        self,
        raw_emb_seq: Tensor,
        act_emb_seq: Tensor,
        mem_rows: Tensor,
        mem_mask: Tensor,
        t_start: int,
        rollout_steps: int = 5,
    ) -> Tensor:
        """Unsupervised next-step + 5-step rollout MSE loss (raw embedding space)."""
        e_hat = self.read_memory(mem_rows, mem_mask)  # (B, 192)
        hs = self.wrapper.history_size
        lo = max(0, t_start + 1 - hs)
        emb_buf = list(raw_emb_seq[:, lo : t_start + 1].unbind(dim=1))
        step_losses = []
        max_steps = min(rollout_steps, act_emb_seq.shape[1] - t_start)
        for s in range(max_steps):
            t = t_start + s
            act_lo = max(0, t + 1 - hs)
            act_hist = act_emb_seq[:, act_lo : t + 1]
            emb_hist = torch.stack(emb_buf[-act_hist.shape[1] :], dim=1)
            pred_raw = self.predict_next_raw(emb_hist, act_hist, e_hat)
            step_losses.append(F.mse_loss(pred_raw, raw_emb_seq[:, t + 1]))
            emb_buf.append(pred_raw)
        next_step_loss = step_losses[0]
        rollout_loss = torch.stack(step_losses).mean()
        return 0.5 * (next_step_loss + rollout_loss)


class _ResidualDeltaHead(nn.Module):
    """3-frame-history LayerNorm residual f_res(h) + u-gated nonlinear Delta_phi(h, u)."""

    def __init__(
        self,
        h_dim: int,
        z_dim: int,
        r: int,
        hidden_dim: int,
        *,
        zero_init_delta: bool = False,
    ) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(h_dim)
        self.f_res = nn.Sequential(
            nn.Linear(h_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, z_dim),
        )
        nn.init.zeros_(self.f_res[-1].weight)
        nn.init.zeros_(self.f_res[-1].bias)

        in_u = h_dim + r
        self.res_in = nn.Linear(in_u, hidden_dim)
        self.mode_gate = nn.Linear(in_u, hidden_dim)
        self.res_mid = nn.Linear(hidden_dim + r, hidden_dim)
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


class NIGCWMJEPAAdapter(nn.Module):
    """Frozen-LeWM NIG-CWM residual adapter (O(r^3) discounted filter + L_NIG-EB in raw space)."""

    def __init__(
        self,
        z_dim: int = 192,
        h_dim: int = HISTORY_FEAT_DIM,
        r: int = 8,
        hidden_dim: int = 164,
        beta: float = 0.95,
        nu_0: float | None = None,
        jitter: float = 1e-6,
    ) -> None:
        super().__init__()
        self.z_dim, self.h_dim, self.r, self.beta, self.jitter = z_dim, h_dim, r, beta, jitter
        self.nu_0 = float(z_dim + 2) if nu_0 is None else float(nu_0)
        self.head = _ResidualDeltaHead(h_dim, z_dim, r, hidden_dim, zero_init_delta=False)
        self.raw_gamma = nn.Parameter(torch.tensor(0.0))
        self.raw_s0 = nn.Parameter(torch.tensor(1.76))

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
        raw_nom_next: Tensor,
        raw_next: Tensor,
    ) -> tuple[FilterState, Tensor, dict[str, Tensor]]:
        eye = torch.eye(self.r, device=h_feat.device, dtype=h_feat.dtype)
        Lambda_tilde = self.beta * state.Lambda + (1.0 - self.beta) * self.gamma * eye
        L_tilde = self._cholesky(Lambda_tilde)
        u_tilde = torch.cholesky_solve((self.beta * state.h).unsqueeze(-1), L_tilde).squeeze(-1)
        pred_res = self.head(h_feat, u_tilde)
        e_k = (raw_next - raw_nom_next) - pred_res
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
        self, raw_seq: Tensor, h_seq: Tensor, raw_nom_seq: Tensor
    ) -> tuple[Tensor, FilterState, dict[str, Tensor]]:
        state = self.init_state(raw_seq.shape[0], raw_seq.device, raw_seq.dtype)
        losses, sigmas, j_norms = [], [], []
        for k in range(h_seq.shape[1]):
            state, step_loss, info = self.step(state, h_seq[:, k], raw_nom_seq[:, k], raw_seq[:, k + 1])
            losses.append(step_loss)
            sigmas.append(info["sigma_hat_sq"])
            j_norms.append(info["j_norm"])
        total_loss = torch.stack(losses, dim=1).sum(dim=1).mean()
        return total_loss, state, {"sigma_hat_sq": torch.stack(sigmas, dim=1), "j_norm": torch.stack(j_norms, dim=1)}

    def counterfactual_certificate(
        self,
        state: FilterState,
        h_feat: Tensor,
        raw_nom_next: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        raw_cf = raw_nom_next + self.head(h_feat, state.u_hat)
        J_ap = self.compute_jacobian(h_feat, state.u_hat)
        L_k = self._cholesky(state.Lambda)
        V = torch.linalg.solve_triangular(L_k, J_ap.mT, upper=False)
        F1 = V.pow(2).sum(dim=(-2, -1))
        F2 = state.s / (state.nu - 2.0).clamp(min=1e-3)
        return raw_cf, F1, F2


class ALPaCAJEPAAdapter(nn.Module):
    """Parameter-matched ALPaCA-JEPA + Forgetting (linear in u, 3-frame history, raw space)."""

    def __init__(
        self,
        z_dim: int = 192,
        h_dim: int = HISTORY_FEAT_DIM,
        r: int = 8,
        hidden_dim: int = 131,
        beta: float = 0.95,
        jitter: float = 1e-6,
    ) -> None:
        super().__init__()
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
        self.raw_sigma_sq = nn.Parameter(torch.tensor(-4.6))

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

    def basis(self, h_feat: Tensor) -> Tensor:
        return self.basis_net(self.norm(h_feat)).view(*h_feat.shape[:-1], self.z_dim, self.r)

    def step(
        self,
        state: ALPaCAState,
        h_feat: Tensor,
        raw_nom_next: Tensor,
        raw_next: Tensor,
    ) -> tuple[ALPaCAState, Tensor]:
        eye = torch.eye(self.r, device=h_feat.device, dtype=h_feat.dtype)
        Lambda_tilde = self.beta * state.Lambda + (1.0 - self.beta) * self.gamma * eye
        L_tilde = self._cholesky(Lambda_tilde)
        u_tilde = torch.cholesky_solve((self.beta * state.h).unsqueeze(-1), L_tilde).squeeze(-1)
        hn = self.norm(h_feat)
        B_k = self.basis_net(hn).view(*h_feat.shape[:-1], self.z_dim, self.r)
        f_r = self.f_res(hn)
        e_k = (raw_next - raw_nom_next) - (f_r + (B_k @ u_tilde.unsqueeze(-1)).squeeze(-1))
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
        self, raw_seq: Tensor, h_seq: Tensor, raw_nom_seq: Tensor
    ) -> tuple[Tensor, ALPaCAState]:
        state = self.init_state(raw_seq.shape[0], raw_seq.device, raw_seq.dtype)
        losses = []
        for k in range(h_seq.shape[1]):
            state, step_loss = self.step(state, h_seq[:, k], raw_nom_seq[:, k], raw_seq[:, k + 1])
            losses.append(step_loss)
        return torch.stack(losses, dim=1).sum(dim=1).mean(), state

    def counterfactual_certificate(
        self,
        state: ALPaCAState,
        h_feat: Tensor,
        raw_nom_next: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        hn = self.norm(h_feat)
        B_ap = self.basis_net(hn).view(*h_feat.shape[:-1], self.z_dim, self.r)
        f_r = self.f_res(hn)
        raw_cf = raw_nom_next + f_r + (B_ap @ state.u_hat.unsqueeze(-1)).squeeze(-1)
        L_k = self._cholesky(state.Lambda)
        V = torch.linalg.solve_triangular(L_k, B_ap.mT, upper=False)
        F1 = V.pow(2).sum(dim=(-2, -1))
        F2 = self.sigma_sq.expand(h_feat.shape[0])
        return raw_cf, F1, F2


class OracleJEPAAdapter(nn.Module):
    """Privileged P_0-anchored physics-conditioned predictor (zero-init at P_0, diagnostic only)."""

    def __init__(
        self,
        wrapper,
        z_dim: int = 192,
        h_dim: int = HISTORY_FEAT_DIM,
        c_dim: int = 9,
        hidden_dim: int = 132,
    ) -> None:
        super().__init__()
        self.__dict__["wrapper"] = wrapper
        self.cond_mlp = nn.Sequential(
            nn.Linear(c_dim, 192),
            nn.SiLU(),
            nn.Linear(192, 192),
            nn.SiLU(),
            nn.Linear(192, z_dim),
        )
        # Strictly zero-initialized conditioning so Oracle(step 0) === P_0 identically
        nn.init.zeros_(self.cond_mlp[-1].weight)
        nn.init.zeros_(self.cond_mlp[-1].bias)
        self.head = _ResidualDeltaHead(h_dim, z_dim, c_dim, hidden_dim, zero_init_delta=True)

    def cond_offset(self, c_true: Tensor) -> Tensor:
        return self.cond_mlp(c_true)

    def predict_next_raw(
        self,
        raw_emb_hist: Tensor,
        act_emb_hist: Tensor,
        h_feat: Tensor,
        c_true: Tensor,
        *,
        cond_add: Tensor | None = None,
    ) -> Tensor:
        e_c = self.cond_offset(c_true) if cond_add is None else cond_add
        raw_p0 = self.wrapper.forward_predictor_raw(raw_emb_hist, act_emb_hist, cond_add=e_c)
        return raw_p0 + self.head(h_feat, c_true)

    def rollout_loss(
        self,
        raw_emb_seq: Tensor,
        act_emb_seq: Tensor,
        a_scaled_seq: Tensor,
        c_true: Tensor,
        t_start: int,
        rollout_steps: int = 5,
    ) -> Tensor:
        """Next-step + 5-step autoregressive rollout raw MSE loss anchored on frozen P_0."""
        e_c = self.cond_offset(c_true)
        hs = self.wrapper.history_size
        emb_buf = list(raw_emb_seq[:, : t_start + 1].unbind(dim=1))
        a_sc_buf = list(a_scaled_seq[:, :t_start].unbind(dim=1))
        step_losses = []
        max_steps = min(rollout_steps, act_emb_seq.shape[1] - t_start)
        for s in range(max_steps):
            t = t_start + s
            act_lo = max(0, t + 1 - hs)
            act_hist = act_emb_seq[:, act_lo : t + 1]
            emb_hist = torch.stack(emb_buf[-act_hist.shape[1] :], dim=1)
            a_cur = a_scaled_seq[:, t]
            h_feat = build_history_features_step(emb_buf, a_sc_buf, a_cur)
            pred_raw = self.predict_next_raw(emb_hist, act_hist, h_feat, c_true, cond_add=e_c)
            step_losses.append(F.mse_loss(pred_raw, raw_emb_seq[:, t + 1]))
            emb_buf.append(pred_raw)
            a_sc_buf.append(a_cur)
        next_step_loss = step_losses[0]
        rollout_loss = torch.stack(step_losses).mean()
        return 0.5 * (next_step_loss + rollout_loss)
