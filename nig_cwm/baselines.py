"""Matched comparators for Stage 0: Nominal predictor and linear ALPaCA baseline."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn


@dataclass
class ALPaCAState:
    """Online conjugate Gaussian linear filter sufficient statistics."""

    u_hat: Tensor
    h: Tensor
    Lambda: Tensor


class NominalPredictor(nn.Module):
    """Unadapted nominal predictor f_phi(z, a)."""

    def __init__(self, z_dim: int, a_dim: int, hidden_dim: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(z_dim + a_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, z_dim),
        )

    def forward(self, z: Tensor, a: Tensor) -> Tensor:
        return z + self.net(torch.cat([z, a], dim=-1))

    def forward_sequence(self, z_seq: Tensor, a_seq: Tensor) -> Tensor:
        preds = [self.forward(z_seq[:, k], a_seq[:, k]) for k in range(a_seq.shape[1])]
        return F.mse_loss(torch.stack(preds, dim=1), z_seq[:, 1:])


class ALPaCABaseline(nn.Module):
    """Globally linear f_phi(z, a) + B_phi(z, a) u with Gaussian EB NLL and forgetting."""

    def __init__(
        self,
        z_dim: int,
        a_dim: int,
        r: int = 4,
        hidden_dim: int = 64,
        beta: float = 0.95,
        jitter: float = 1e-6,
    ) -> None:
        super().__init__()
        self.z_dim, self.a_dim, self.r, self.beta, self.jitter = z_dim, a_dim, r, beta, jitter
        self.nominal_net = nn.Sequential(
            nn.Linear(z_dim + a_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, z_dim),
        )
        self.basis_net = nn.Sequential(
            nn.Linear(z_dim + a_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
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

    def f_nominal(self, z: Tensor, a: Tensor) -> Tensor:
        return z + self.nominal_net(torch.cat([z, a], dim=-1))

    def basis(self, z: Tensor, a: Tensor) -> Tensor:
        return self.basis_net(torch.cat([z, a], dim=-1)).view(*z.shape[:-1], self.z_dim, self.r)

    def predict(self, z: Tensor, a: Tensor, u: Tensor) -> Tensor:
        return self.f_nominal(z, a) + (self.basis(z, a) @ u.unsqueeze(-1)).squeeze(-1)

    def step(self, state: ALPaCAState, z_k: Tensor, a_k: Tensor, z_next: Tensor) -> tuple[ALPaCAState, Tensor]:
        eye = torch.eye(self.r, device=z_k.device, dtype=z_k.dtype)
        Lambda_tilde = self.beta * state.Lambda + (1.0 - self.beta) * self.gamma * eye
        L_tilde = self._cholesky(Lambda_tilde)
        u_tilde = torch.cholesky_solve((self.beta * state.h).unsqueeze(-1), L_tilde).squeeze(-1)
        B_k = self.basis(z_k, a_k)
        e_k = z_next - (self.f_nominal(z_k, a_k) + (B_k @ u_tilde.unsqueeze(-1)).squeeze(-1))
        BtB = B_k.mT @ B_k
        Lambda_k = Lambda_tilde + BtB
        L_k = self._cholesky(Lambda_k)
        bt_e = (B_k.mT @ e_k.unsqueeze(-1)).squeeze(-1)
        h_k = self.beta * state.h + bt_e + (BtB @ u_tilde.unsqueeze(-1)).squeeze(-1)
        inv_bt_e = torch.cholesky_solve(bt_e.unsqueeze(-1), L_k).squeeze(-1)
        u_hat_k = u_tilde + inv_bt_e
        q_k = (e_k.pow(2).sum(dim=-1) - (bt_e * inv_bt_e).sum(dim=-1)).clamp(min=0.0)
        logdet_diff = 2.0 * (L_k.diagonal(dim1=-2, dim2=-1).log().sum(-1) - L_tilde.diagonal(dim1=-2, dim2=-1).log().sum(-1))
        step_loss = 0.5 * (logdet_diff + self.z_dim * self.sigma_sq.log() + q_k / self.sigma_sq)
        return ALPaCAState(u_hat=u_hat_k, h=h_k, Lambda=Lambda_k), step_loss

    def forward_sequence(self, z_seq: Tensor, a_seq: Tensor) -> tuple[Tensor, ALPaCAState]:
        state = self.init_state(z_seq.shape[0], z_seq.device, z_seq.dtype)
        losses = []
        for k in range(a_seq.shape[1]):
            state, step_loss = self.step(state, z_seq[:, k], a_seq[:, k], z_seq[:, k + 1])
            losses.append(step_loss)
        return torch.stack(losses, dim=1).sum(dim=1).mean(), state

    def counterfactual_certificate(self, state: ALPaCAState, z_t: Tensor, a_prime: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        z_cf = self.predict(z_t, a_prime, state.u_hat)
        B_ap = self.basis(z_t, a_prime)
        L_k = self._cholesky(state.Lambda)
        V = torch.linalg.solve_triangular(L_k, B_ap.mT, upper=False)
        F1 = V.pow(2).sum(dim=(-2, -1))
        F2 = self.sigma_sq.expand(z_t.shape[0])
        return z_cf, F1, F2
