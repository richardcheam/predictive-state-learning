"""Frozen-encoder latent pre-whitening fitted strictly on nominal rollouts."""

from __future__ import annotations

import torch
from torch import Tensor, nn


class LatentPreWhitener(nn.Module):
    """Affine ZCA whitening transform fitted on nominal training latents."""

    def __init__(
        self,
        dim: int,
        eps_w: float = 1e-5,
        relative_eps: float | None = None,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.eps_w = eps_w
        self.relative_eps = relative_eps
        self.eigenvalue_stats: dict[str, float] = {}
        self.register_buffer("mu_0", torch.zeros(dim))
        self.register_buffer("W_0", torch.eye(dim))
        self.register_buffer("W_0_inv", torch.eye(dim))
        self.register_buffer("diag_inv_std", torch.ones(dim))
        self.register_buffer("fitted", torch.tensor(False, dtype=torch.bool))

    @torch.no_grad()
    def fit(self, nominal_latents: Tensor) -> "LatentPreWhitener":
        """Fit mean and ZCA whitening matrix from nominal training samples (N, d)."""
        x = nominal_latents.reshape(-1, self.dim).to(dtype=torch.float64)
        if x.shape[0] < 2:
            raise ValueError("Need at least 2 nominal samples to fit whitening.")
        mu = x.mean(dim=0)
        centered = x - mu
        diag_var = centered.pow(2).mean(dim=0)
        diag_inv_std = (diag_var + 1e-2).rsqrt()
        cov = (centered.T @ centered) / float(x.shape[0] - 1)
        cov = 0.5 * (cov + cov.T)
        evals, evecs = torch.linalg.eigh(cov)
        evals_pos = evals.clamp(min=0.0)
        eff_eps = float(self.eps_w)
        if self.relative_eps is not None:
            eff_eps = max(eff_eps, float(self.relative_eps) * float(evals_pos.mean()))
        evals_reg = evals_pos + eff_eps
        sorted_evals = torch.sort(evals_pos).values
        self.eigenvalue_stats = {
            "min": float(sorted_evals[0]),
            "p10": float(torch.quantile(sorted_evals, 0.10)),
            "median": float(torch.quantile(sorted_evals, 0.50)),
            "max": float(sorted_evals[-1]),
            "mean": float(evals_pos.mean()),
            "eff_eps": float(eff_eps),
        }
        w0 = (evecs * evals_reg.rsqrt().unsqueeze(0)) @ evecs.T
        w0_inv = (evecs * evals_reg.sqrt().unsqueeze(0)) @ evecs.T
        self.mu_0.copy_(mu.to(dtype=self.mu_0.dtype, device=self.mu_0.device))
        self.W_0.copy_(w0.to(dtype=self.W_0.dtype, device=self.W_0.device))
        self.W_0_inv.copy_(w0_inv.to(dtype=self.W_0_inv.dtype, device=self.W_0_inv.device))
        self.diag_inv_std.copy_(diag_inv_std.to(dtype=self.diag_inv_std.dtype, device=self.diag_inv_std.device))
        self.fitted.fill_(True)
        return self

    def standardize_diag(self, x: Tensor) -> Tensor:
        """Normalize raw encoder latents (..., d) by marginal standard deviation."""
        return (x - self.mu_0) * self.diag_inv_std

    def transform(self, x: Tensor) -> Tensor:
        """Map raw encoder latents (..., d) to whitened latents z_t."""
        return (x - self.mu_0) @ self.W_0.T

    def unwhiten(self, z: Tensor) -> Tensor:
        """Inverse map from whitened latents (..., d) back to encoder space."""
        return z @ self.W_0_inv.T + self.mu_0

    def forward(self, x: Tensor) -> Tensor:
        return self.transform(x)
