"""Core NIG-CWM predictor, O(r^3) discounted filter, L_NIG-EB loss, and certificates."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.func import functional_call, jacfwd, vmap


@dataclass
class FilterState:
    """Sufficient statistics for the per-episode discounted NIG online filter."""

    u_hat: Tensor
    h: Tensor
    Lambda: Tensor
    nu: Tensor
    s: Tensor


class GatedResidualPredictor(nn.Module):
    """Nominal predictor f_phi(z, a) + u-gated residual Delta_phi(z, a, u)."""

    def __init__(self, z_dim: int, a_dim: int, r: int, hidden_dim: int = 64) -> None:
        super().__init__()
        self.nominal_net = nn.Sequential(
            nn.Linear(z_dim + a_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, z_dim),
        )
        in_u = z_dim + a_dim + r
        self.res_in = nn.Linear(in_u, hidden_dim)
        self.mode_gate = nn.Linear(in_u, hidden_dim)
        self.res_mid = nn.Linear(hidden_dim + r, hidden_dim)
        self.res_out = nn.Linear(hidden_dim, z_dim, bias=False)

    def f_nominal(self, z: Tensor, a: Tensor) -> Tensor:
        return z + self.nominal_net(torch.cat([z, a], dim=-1))

    def _delta_raw(self, z: Tensor, a: Tensor, u: Tensor) -> Tensor:
        zau = torch.cat([z, a, u], dim=-1)
        h = F.silu(self.res_in(zau))
        gate = torch.sigmoid(self.mode_gate(zau))
        return self.res_out(gate * F.silu(self.res_mid(torch.cat([h, u], dim=-1))))

    def delta(self, z: Tensor, a: Tensor, u: Tensor) -> Tensor:
        return self._delta_raw(z, a, u) - self._delta_raw(z, a, torch.zeros_like(u))

    def forward(self, z: Tensor, a: Tensor, u: Tensor, *, raw_delta: bool = False) -> Tensor:
        return self._delta_raw(z, a, u) if raw_delta else self.f_nominal(z, a) + self.delta(z, a, u)


class NIGCWM(nn.Module):
    """Discounted Normal-Inverse-Gamma Counterfactual World Model."""

    def __init__(
        self,
        z_dim: int,
        a_dim: int,
        r: int = 4,
        hidden_dim: int = 64,
        beta: float = 0.95,
        nu_0: float | None = None,
        jitter: float = 1e-6,
    ) -> None:
        super().__init__()
        self.z_dim, self.a_dim, self.r, self.beta, self.jitter = z_dim, a_dim, r, beta, jitter
        self.nu_0 = float(z_dim + 2) if nu_0 is None else float(nu_0)
        self.predictor = GatedResidualPredictor(z_dim, a_dim, r, hidden_dim)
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
        params = dict(self.predictor.named_parameters())
        fn = lambda zi, ai, ui: functional_call(self.predictor, params, (zi, ai, ui), {"raw_delta": True})
        return vmap(jacfwd(fn, argnums=2))(z, a, u)

    def step(self, state: FilterState, z_k: Tensor, a_k: Tensor, z_next: Tensor) -> tuple[FilterState, Tensor, dict[str, Tensor]]:
        eye = torch.eye(self.r, device=z_k.device, dtype=z_k.dtype)
        Lambda_tilde = self.beta * state.Lambda + (1.0 - self.beta) * self.gamma * eye
        L_tilde = self._cholesky(Lambda_tilde)
        u_tilde = torch.cholesky_solve((self.beta * state.h).unsqueeze(-1), L_tilde).squeeze(-1)
        e_k = z_next - self.predictor(z_k, a_k, u_tilde)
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
        logdet_diff = 2.0 * (L_k.diagonal(dim1=-2, dim2=-1).log().sum(-1) - L_tilde.diagonal(dim1=-2, dim2=-1).log().sum(-1))
        step_loss = 0.5 * (logdet_diff + self.z_dim * state.s.log() + (state.nu + self.z_dim) * torch.log1p(q_k / state.s))
        new_state = FilterState(u_hat=u_hat_k, h=h_k, Lambda=Lambda_k, nu=nu_k, s=s_k)
        return new_state, step_loss, {"q_k": q_k, "sigma_hat_sq": sigma_hat_sq, "J_k": J_k, "Lambda_tilde": Lambda_tilde, "Lambda_k": Lambda_k}

    def forward_sequence(self, z_seq: Tensor, a_seq: Tensor) -> tuple[Tensor, FilterState, dict[str, Tensor]]:
        state = self.init_state(z_seq.shape[0], z_seq.device, z_seq.dtype)
        losses, sigmas, j_norms = [], [], []
        for k in range(a_seq.shape[1]):
            state, step_loss, info = self.step(state, z_seq[:, k], a_seq[:, k], z_seq[:, k + 1])
            losses.append(step_loss)
            sigmas.append(info["sigma_hat_sq"])
            j_norms.append(info["J_k"].norm(dim=(-2, -1)))
        total_loss = torch.stack(losses, dim=1).sum(dim=1).mean()
        return total_loss, state, {"sigma_hat_sq": torch.stack(sigmas, dim=1), "j_norm": torch.stack(j_norms, dim=1)}

    def counterfactual_certificate(self, state: FilterState, z_t: Tensor, a_prime: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        z_cf = self.predictor(z_t, a_prime, state.u_hat)
        J_ap = self.compute_jacobian(z_t, a_prime, state.u_hat)
        L_k = self._cholesky(state.Lambda)
        V = torch.linalg.solve_triangular(L_k, J_ap.mT, upper=False)
        F1 = V.pow(2).sum(dim=(-2, -1))
        F2 = state.s / (state.nu - 2.0).clamp(min=1e-3)
        return z_cf, F1, F2
