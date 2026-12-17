"""Stage 1 matched-capacity JEPA residual adapters, LeMemoire reader, ALPaCA, NIG-CWM, and Oracle."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.func import functional_call, jacfwd, vmap

from nig_cwm.baselines import ALPaCAState
from nig_cwm.model import FilterState


class NominalLeWMAdapter(nn.Module):
    """Unadapted frozen LeWM predictor in whitened latent space."""

    def __init__(self, wrapper) -> None:
        super().__init__()
        self.__dict__["wrapper"] = wrapper

    @torch.no_grad()
    def predict_next(self, raw_emb_hist: Tensor, act_emb_hist: Tensor) -> Tensor:
        return self.wrapper.predict_next_whitened(raw_emb_hist, act_emb_hist)


class CWMAdapter(nn.Module):
    """Counterfactual World Model (arXiv:2611.24778) additive residual transfer."""

    def __init__(self, wrapper) -> None:
        super().__init__()
        self.__dict__["wrapper"] = wrapper

    @torch.no_grad()
    def compute_residual(self, z_obs: Tensor, z_nom: Tensor) -> Tensor:
        return z_obs - z_nom

    @torch.no_grad()
    def predict_next(self, raw_emb_hist: Tensor, act_emb_hist: Tensor, last_residual: Tensor) -> Tensor:
        z_nom = self.wrapper.predict_next_whitened(raw_emb_hist, act_emb_hist)
        return z_nom + last_residual


class LeMemoireAdapter(nn.Module):
    """Exact Appendix A (arXiv:2611.38780v1) unsupervised memory reader for LeWM PushT."""

    def __init__(self, wrapper, embed_dim: int = 192) -> None:
        super().__init__()
        self.__dict__["wrapper"] = wrapper
        self.embed_dim = embed_dim
        row_dim = 4 * embed_dim  # (z_i, a_emb_i, z_{i+1}, surprise_i)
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
            # Pad action window to match emb_buf length if needed
            emb_hist = torch.stack(emb_buf[-act_hist.shape[1] :], dim=1)
            pred_raw = self.predict_next_raw(emb_hist, act_hist, e_hat)
            step_losses.append(F.mse_loss(pred_raw, raw_emb_seq[:, t + 1]))
            emb_buf.append(pred_raw)
        next_step_loss = step_losses[0]
        rollout_loss = torch.stack(step_losses).mean()
        return 0.5 * (next_step_loss + rollout_loss)


class _ResidualDeltaHead(nn.Module):
    """Nominal residual f_res(z, a) + u-gated nonlinear residual Delta_phi(z, a, u)."""

    def __init__(self, z_dim: int, a_dim: int, r: int, hidden_dim: int) -> None:
        super().__init__()
        self.f_res = nn.Sequential(
            nn.Linear(z_dim + a_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, z_dim),
        )
        nn.init.zeros_(self.f_res[-1].weight)
        nn.init.zeros_(self.f_res[-1].bias)

        in_u = z_dim + a_dim + r
        self.res_in = nn.Linear(in_u, hidden_dim)
        self.mode_gate = nn.Linear(in_u, hidden_dim)
        self.res_mid = nn.Linear(hidden_dim + r, hidden_dim)
        self.res_out = nn.Linear(hidden_dim, z_dim, bias=False)

    def nominal_res(self, z: Tensor, a: Tensor) -> Tensor:
        return self.f_res(torch.cat([z, a], dim=-1))

    def _delta_raw(self, z: Tensor, a: Tensor, u: Tensor) -> Tensor:
        zau = torch.cat([z, a, u], dim=-1)
        h = F.silu(self.res_in(zau))
        gate = torch.sigmoid(self.mode_gate(zau))
        return self.res_out(gate * F.silu(self.res_mid(torch.cat([h, u], dim=-1))))

    def delta(self, z: Tensor, a: Tensor, u: Tensor) -> Tensor:
        return self._delta_raw(z, a, u) - self._delta_raw(z, a, torch.zeros_like(u))

    def forward(self, z: Tensor, a: Tensor, u: Tensor, *, raw_delta: bool = False) -> Tensor:
        return self._delta_raw(z, a, u) if raw_delta else self.nominal_res(z, a) + self.delta(z, a, u)


class NIGCWMJEPAAdapter(nn.Module):
    """Frozen-LeWM NIG-CWM residual adapter (O(r^3) discounted filter + L_NIG-EB)."""

    def __init__(
        self,
        z_dim: int = 192,
        a_dim: int = 10,
        r: int = 8,
        hidden_dim: int = 248,
        beta: float = 0.95,
        nu_0: float | None = None,
        jitter: float = 1e-6,
    ) -> None:
        super().__init__()
        self.z_dim, self.a_dim, self.r, self.beta, self.jitter = z_dim, a_dim, r, beta, jitter
        self.nu_0 = float(z_dim + 2) if nu_0 is None else float(nu_0)
        self.head = _ResidualDeltaHead(z_dim, a_dim, r, hidden_dim)
        self.raw_gamma = nn.Parameter(torch.tensor(0.0))
        self.raw_s0 = nn.Parameter(torch.tensor(0.0))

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

    def compute_jacobian(self, z: Tensor, a: Tensor, u: Tensor) -> Tensor:
        params = dict(self.head.named_parameters())
        fn = lambda zi, ai, ui: functional_call(self.head, params, (zi, ai, ui), {"raw_delta": True})
        return vmap(jacfwd(fn, argnums=2))(z, a, u)

    def step(
        self,
        state: FilterState,
        z_k: Tensor,
        a_k: Tensor,
        z_nom_next: Tensor,
        z_next: Tensor,
    ) -> tuple[FilterState, Tensor, dict[str, Tensor]]:
        eye = torch.eye(self.r, device=z_k.device, dtype=z_k.dtype)
        Lambda_tilde = self.beta * state.Lambda + (1.0 - self.beta) * self.gamma * eye
        L_tilde = self._cholesky(Lambda_tilde)
        u_tilde = torch.cholesky_solve((self.beta * state.h).unsqueeze(-1), L_tilde).squeeze(-1)
        pred_res = self.head(z_k, a_k, u_tilde)
        e_k = (z_next - z_nom_next) - pred_res
        J_k = self.compute_jacobian(z_k, a_k, u_tilde)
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

    def forward_sequence(self, z_seq: Tensor, a_seq: Tensor, z_nom_seq: Tensor) -> tuple[Tensor, FilterState, dict[str, Tensor]]:
        state = self.init_state(z_seq.shape[0], z_seq.device, z_seq.dtype)
        losses, sigmas, j_norms = [], [], []
        for k in range(a_seq.shape[1]):
            state, step_loss, info = self.step(state, z_seq[:, k], a_seq[:, k], z_nom_seq[:, k], z_seq[:, k + 1])
            losses.append(step_loss)
            sigmas.append(info["sigma_hat_sq"])
            j_norms.append(info["j_norm"])
        total_loss = torch.stack(losses, dim=1).sum(dim=1).mean()
        return total_loss, state, {"sigma_hat_sq": torch.stack(sigmas, dim=1), "j_norm": torch.stack(j_norms, dim=1)}

    def counterfactual_certificate(
        self,
        state: FilterState,
        z_t: Tensor,
        a_prime: Tensor,
        z_nom_next: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        z_cf = z_nom_next + self.head(z_t, a_prime, state.u_hat)
        J_ap = self.compute_jacobian(z_t, a_prime, state.u_hat)
        L_k = self._cholesky(state.Lambda)
        V = torch.linalg.solve_triangular(L_k, J_ap.mT, upper=False)
        F1 = V.pow(2).sum(dim=(-2, -1))
        F2 = state.s / (state.nu - 2.0).clamp(min=1e-3)
        return z_cf, F1, F2


class ALPaCAJEPAAdapter(nn.Module):
    """Parameter-matched ALPaCA-JEPA + Forgetting (linear in u, Gaussian EB NLL)."""

    def __init__(
        self,
        z_dim: int = 192,
        a_dim: int = 10,
        r: int = 8,
        hidden_dim: int = 168,
        beta: float = 0.95,
        jitter: float = 1e-6,
    ) -> None:
        super().__init__()
        self.z_dim, self.a_dim, self.r, self.beta, self.jitter = z_dim, a_dim, r, beta, jitter
        self.f_res = nn.Sequential(
            nn.Linear(z_dim + a_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, z_dim),
        )
        nn.init.zeros_(self.f_res[-1].weight)
        nn.init.zeros_(self.f_res[-1].bias)
        self.basis_net = nn.Sequential(
            nn.Linear(z_dim + a_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, z_dim * r),
        )
        self.raw_gamma = nn.Parameter(torch.tensor(0.0))
        self.raw_sigma_sq = nn.Parameter(torch.tensor(0.0))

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

    def basis(self, z: Tensor, a: Tensor) -> Tensor:
        return self.basis_net(torch.cat([z, a], dim=-1)).view(*z.shape[:-1], self.z_dim, self.r)

    def step(
        self,
        state: ALPaCAState,
        z_k: Tensor,
        a_k: Tensor,
        z_nom_next: Tensor,
        z_next: Tensor,
    ) -> tuple[ALPaCAState, Tensor]:
        eye = torch.eye(self.r, device=z_k.device, dtype=z_k.dtype)
        Lambda_tilde = self.beta * state.Lambda + (1.0 - self.beta) * self.gamma * eye
        L_tilde = self._cholesky(Lambda_tilde)
        u_tilde = torch.cholesky_solve((self.beta * state.h).unsqueeze(-1), L_tilde).squeeze(-1)
        B_k = self.basis(z_k, a_k)
        f_r = self.f_res(torch.cat([z_k, a_k], dim=-1))
        e_k = (z_next - z_nom_next) - (f_r + (B_k @ u_tilde.unsqueeze(-1)).squeeze(-1))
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

    def forward_sequence(self, z_seq: Tensor, a_seq: Tensor, z_nom_seq: Tensor) -> tuple[Tensor, ALPaCAState]:
        state = self.init_state(z_seq.shape[0], z_seq.device, z_seq.dtype)
        losses = []
        for k in range(a_seq.shape[1]):
            state, step_loss = self.step(state, z_seq[:, k], a_seq[:, k], z_nom_seq[:, k], z_seq[:, k + 1])
            losses.append(step_loss)
        return torch.stack(losses, dim=1).sum(dim=1).mean(), state

    def counterfactual_certificate(
        self,
        state: ALPaCAState,
        z_t: Tensor,
        a_prime: Tensor,
        z_nom_next: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        B_ap = self.basis(z_t, a_prime)
        f_r = self.f_res(torch.cat([z_t, a_prime], dim=-1))
        z_cf = z_nom_next + f_r + (B_ap @ state.u_hat.unsqueeze(-1)).squeeze(-1)
        L_k = self._cholesky(state.Lambda)
        V = torch.linalg.solve_triangular(L_k, B_ap.mT, upper=False)
        F1 = V.pow(2).sum(dim=(-2, -1))
        F2 = self.sigma_sq.expand(z_t.shape[0])
        return z_cf, F1, F2


class OracleJEPAAdapter(nn.Module):
    """Privileged ground-truth physics conditioned predictor (diagnostic headroom only)."""

    def __init__(self, z_dim: int = 192, a_dim: int = 10, c_dim: int = 9, hidden_dim: int = 248) -> None:
        super().__init__()
        self.head = _ResidualDeltaHead(z_dim, a_dim, c_dim, hidden_dim)

    def predict_next(self, z_t: Tensor, a_t: Tensor, c_true: Tensor, z_nom_next: Tensor) -> Tensor:
        return z_nom_next + self.head(z_t, a_t, c_true)

    def forward_sequence(self, z_seq: Tensor, a_seq: Tensor, c_true: Tensor, z_nom_seq: Tensor) -> Tensor:
        preds = [
            self.predict_next(z_seq[:, k], a_seq[:, k], c_true, z_nom_seq[:, k]) for k in range(a_seq.shape[1])
        ]
        return F.mse_loss(torch.stack(preds, dim=1), z_seq[:, 1:])
