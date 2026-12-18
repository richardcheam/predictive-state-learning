"""Strictly parameter-matched Step B predictors & online adapters in raw DINOv2-S feature space."""

from __future__ import annotations

import copy

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.func import functional_call, jacfwd, vmap

from nig_cwm.baselines import ALPaCAState
from nig_cwm.model import FilterState


class _PreLNResBlock(nn.Module):
    """Pre-LayerNorm width-matched MLP block matching CWM predictor architecture."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.ln = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim)
        self.fc2 = nn.Linear(dim, dim)

    def forward(self, x: Tensor) -> Tensor:
        h = F.silu(self.fc1(self.ln(x)))
        return x + self.fc2(h)


class BlindFactualPredictor(nn.Module):
    """Nominal CWM factual world model f_phi(z_t, a_t) -> z_{t+1} in raw DINOv2-S space (zero ZCA)."""

    def __init__(
        self,
        z_dim: int = 384,
        a_dim: int = 2,
        hidden_dim: int = 1024,
        action_limit: float = 1.0,
        z_mean: Tensor | None = None,
        z_std: Tensor | None = None,
        disp_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.z_dim = z_dim
        self.a_dim = a_dim
        self.action_limit = float(max(action_limit, 1e-6))
        self.register_buffer("z_mean", torch.zeros(z_dim) if z_mean is None else z_mean.detach().clone().float())
        self.register_buffer("z_std", torch.ones(z_dim) if z_std is None else z_std.detach().clone().float().clamp(min=1e-4))
        self.register_buffer("disp_scale", torch.tensor(float(max(disp_scale, 1e-4)), dtype=torch.float32))
        self.net = nn.Sequential(
            nn.Linear(z_dim + a_dim, hidden_dim),
            _PreLNResBlock(hidden_dim),
            _PreLNResBlock(hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, z_dim),
        )

    def normalize_inputs(self, z: Tensor, a: Tensor) -> Tensor:
        zn = (z - self.z_mean.to(device=z.device, dtype=z.dtype)) / self.z_std.to(device=z.device, dtype=z.dtype)
        an = a / self.action_limit
        return torch.cat([zn, an], dim=-1)

    def forward(self, z: Tensor, a: Tensor) -> Tensor:
        """Predict next raw latent z_{t+1} = z_t + disp_scale * delta."""
        orig_shape = z.shape[:-1]
        zf = z.reshape(-1, self.z_dim)
        af = a.reshape(-1, self.a_dim)
        pred_disp = self.net(self.normalize_inputs(zf, af))
        out = zf + self.disp_scale.to(device=z.device, dtype=z.dtype) * pred_disp
        return out.reshape(*orig_shape, self.z_dim)


class PhysicalReadoutHead(nn.Module):
    """Frozen linear/MLP state readout pi(z_t) -> physical primary coordinates (matching cwm/readout.py)."""

    def __init__(
        self,
        z_dim: int = 384,
        p_dim: int = 2,
        hidden_dim: int = 256,
        xm: Tensor | None = None,
        xs: Tensor | None = None,
        ym: Tensor | None = None,
        ys: Tensor | None = None,
    ) -> None:
        super().__init__()
        self.z_dim = z_dim
        self.p_dim = p_dim
        self.register_buffer("xm", torch.zeros(z_dim) if xm is None else xm.detach().clone().float())
        self.register_buffer("xs", torch.ones(z_dim) if xs is None else xs.detach().clone().float().clamp(min=1e-4))
        self.register_buffer("ym", torch.zeros(p_dim) if ym is None else ym.detach().clone().float())
        self.register_buffer("ys", torch.ones(p_dim) if ys is None else ys.detach().clone().float().clamp(min=1e-4))
        self.net = nn.Sequential(
            nn.Linear(z_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, p_dim),
        )

    def forward(self, z: Tensor) -> Tensor:
        zn = (z - self.xm.to(device=z.device, dtype=z.dtype)) / self.xs.to(device=z.device, dtype=z.dtype)
        return self.net(zn) * self.ys.to(device=z.device, dtype=z.dtype) + self.ym.to(device=z.device, dtype=z.dtype)


def apply_residual_transport(z_obs_next: Tensor, pred_z: Tensor) -> Tensor:
    """Apply CWM residual_transport: z_{t+1}^{obs} + (g(z_t, a') - g(z_t, a_factual)).

    z_obs_next: (..., d); pred_z: (..., K, d) with index 0 equal to g(z_t, a_factual).
    """
    return z_obs_next.unsqueeze(-2) + (pred_z - pred_z[..., :1, :])


def apply_readout_transport(
    readout: PhysicalReadoutHead,
    z_obs_next: Tensor,
    pred_z: Tensor,
) -> Tensor:
    """Apply CWM readout_transport: pi(z_{t+1}^{obs}) + (pi(g(z_t, a')) - pi(g(z_t, a_factual)))."""
    pi_obs = readout(z_obs_next)
    pi_pred = readout(pred_z)
    return pi_obs.unsqueeze(-2) + (pi_pred - pi_pred[..., :1, :])


class CWMTransportAdapter(nn.Module):
    """Exact CWM residual_transport & readout_transport (galilai-group/counterfactual-WM)."""

    def __init__(self, f_nom: BlindFactualPredictor, readout: PhysicalReadoutHead) -> None:
        super().__init__()
        self.f_nom = f_nom
        self.readout = readout

    @torch.no_grad()
    def predict_cf_latent(self, z_t: Tensor, a_factual: Tensor, z_obs_next: Tensor, a_queries: Tensor) -> Tensor:
        """z_t: (..., d), a_factual: (..., a), z_obs_next: (..., d), a_queries: (..., K, a) -> (..., K, d)."""
        k = a_queries.shape[-2]
        z_rep = z_t.unsqueeze(-2).expand(*z_t.shape[:-1], k, self.f_nom.z_dim)
        p_queries = self.f_nom(z_rep, a_queries)
        p_fact = self.f_nom(z_t, a_factual).unsqueeze(-2)
        return z_obs_next.unsqueeze(-2) + (p_queries - p_fact)

    @torch.no_grad()
    def predict_cf_readout(self, z_t: Tensor, a_factual: Tensor, z_obs_next: Tensor, a_queries: Tensor) -> Tensor:
        """Official readout_transport: pi(z_obs_next) + pi(mu(z_t, a')) - pi(mu(z_t, a_factual))."""
        k = a_queries.shape[-2]
        z_rep = z_t.unsqueeze(-2).expand(*z_t.shape[:-1], k, self.f_nom.z_dim)
        pi_queries = self.readout(self.f_nom(z_rep, a_queries))
        pi_fact = self.readout(self.f_nom(z_t, a_factual)).unsqueeze(-2)
        return self.readout(z_obs_next).unsqueeze(-2) + (pi_queries - pi_fact)


class _ResidualDeltaHeadCWM(nn.Module):
    """Normalized f_res(x) + u-gated nonlinear Delta_phi(x, u) with structural Delta(x, 0) === 0."""

    def __init__(
        self,
        in_dim: int,
        z_dim: int,
        u_dim: int,
        hidden_dim: int,
        *,
        zero_init_delta: bool = False,
    ) -> None:
        super().__init__()
        self.f_res = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, z_dim),
        )
        nn.init.zeros_(self.f_res[-1].weight)
        nn.init.zeros_(self.f_res[-1].bias)

        in_u = in_dim + u_dim
        self.res_in = nn.Linear(in_u, hidden_dim)
        self.mode_gate = nn.Linear(in_u, hidden_dim)
        nn.init.zeros_(self.mode_gate.bias)  # non-saturated sigmoid(0) = 0.5
        self.res_mid = nn.Linear(hidden_dim + u_dim, hidden_dim)
        self.res_out = nn.Linear(hidden_dim, z_dim, bias=False)
        if zero_init_delta:
            nn.init.zeros_(self.res_out.weight)
        else:
            nn.init.normal_(self.res_out.weight, mean=0.0, std=1e-2)

    def _delta_raw(self, x: Tensor, u: Tensor) -> Tensor:
        xu = torch.cat([x, u], dim=-1)
        h = F.silu(self.res_in(xu))
        gate = torch.sigmoid(self.mode_gate(xu))
        return self.res_out(gate * F.silu(self.res_mid(torch.cat([h, u], dim=-1))))

    def delta(self, x: Tensor, u: Tensor) -> Tensor:
        return self._delta_raw(x, u) - self._delta_raw(x, torch.zeros_like(u))

    def forward(self, x: Tensor, u: Tensor, *, raw_delta: bool = False) -> Tensor:
        return self._delta_raw(x, u) if raw_delta else self.f_res(x) + self.delta(x, u)


class NIGCWMCWMAdapter(nn.Module):
    """f_phi-anchored nonlinear NIG-CWM with O(r^3) discounted filter & Two-Factor certificate."""

    def __init__(
        self,
        f_nom: BlindFactualPredictor,
        r: int = 8,
        hidden_dim: int = 384,
        beta: float = 0.95,
        nu_0: float | None = None,
        jitter: float = 1e-6,
    ) -> None:
        super().__init__()
        self.__dict__["f_nom"] = f_nom
        self.z_dim = f_nom.z_dim
        self.a_dim = f_nom.a_dim
        self.in_dim = self.z_dim + self.a_dim
        self.r = r
        self.beta = float(beta)
        self.jitter = float(jitter)
        self.nu_0 = float(self.z_dim + 2) if nu_0 is None else float(nu_0)
        self.head = _ResidualDeltaHeadCWM(self.in_dim, self.z_dim, r, hidden_dim, zero_init_delta=False)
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

    def compute_jacobian(self, x_norm: Tensor, u: Tensor) -> Tensor:
        params = dict(self.head.named_parameters())
        fn = lambda xi, ui: functional_call(self.head, params, (xi, ui), {"raw_delta": True})
        return vmap(jacfwd(fn, argnums=1))(x_norm, u)

    def step(
        self,
        state: FilterState,
        z_t: Tensor,
        a_t: Tensor,
        z_base_next: Tensor,
        z_next: Tensor,
    ) -> tuple[FilterState, Tensor, dict[str, Tensor]]:
        eye = torch.eye(self.r, device=z_t.device, dtype=z_t.dtype)
        Lambda_tilde = self.beta * state.Lambda + (1.0 - self.beta) * self.gamma * eye
        L_tilde = self._cholesky(Lambda_tilde)
        u_tilde = torch.cholesky_solve((self.beta * state.h).unsqueeze(-1), L_tilde).squeeze(-1)

        scale = self.f_nom.disp_scale.to(device=z_t.device, dtype=z_t.dtype)
        x_norm = self.f_nom.normalize_inputs(z_t, a_t)
        target_res = (z_next - z_base_next) / scale
        pred_res = self.head(x_norm, u_tilde)
        e_k = target_res - pred_res

        J_k = self.compute_jacobian(x_norm, u_tilde)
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
        act_seq: Tensor,
        z_base_seq: Tensor | None = None,
    ) -> tuple[Tensor, FilterState, dict[str, Tensor]]:
        if z_base_seq is None:
            with torch.no_grad():
                z_base_seq = self.f_nom(z_seq[:, :-1], act_seq)
        t_steps = act_seq.shape[1]
        state = self.init_state(z_seq.shape[0], z_seq.device, z_seq.dtype)
        losses, sigmas, j_norms = [], [], []
        for k in range(t_steps):
            state, step_loss, info = self.step(state, z_seq[:, k], act_seq[:, k], z_base_seq[:, k], z_seq[:, k + 1])
            losses.append(step_loss)
            sigmas.append(info["sigma_hat_sq"])
            j_norms.append(info["j_norm"])
        loss = torch.stack(losses, dim=1).sum(dim=1).mean() / max(1, t_steps * self.z_dim)
        return loss, state, {"sigma_hat_sq": torch.stack(sigmas, dim=1), "j_norm": torch.stack(j_norms, dim=1)}

    def counterfactual_certificate(
        self,
        state: FilterState,
        z_t: Tensor,
        a_query: Tensor,
        z_base_query: Tensor | None = None,
        *,
        compute_f1: bool = True,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Return (z_cf, F1, F2) for batch (B,) of queries."""
        if z_base_query is None:
            with torch.no_grad():
                z_base_query = self.f_nom(z_t, a_query)
        scale = self.f_nom.disp_scale.to(device=z_t.device, dtype=z_t.dtype)
        x_norm = self.f_nom.normalize_inputs(z_t, a_query)
        z_cf = z_base_query + scale * self.head(x_norm, state.u_hat)
        F2 = state.s / (state.nu - 2.0).clamp(min=1e-3)
        if not compute_f1:
            return z_cf, torch.zeros_like(F2), F2
        J_ap = self.compute_jacobian(x_norm, state.u_hat)
        L_k = self._cholesky(state.Lambda)
        V = torch.linalg.solve_triangular(L_k, J_ap.mT, upper=False)
        F1 = V.pow(2).sum(dim=(-2, -1))
        return z_cf, F1, F2


class ALPaCACWMAdapter(nn.Module):
    """Parameter-matched ALPaCA-JEPA + Forgetting (globally linear in u) anchored to f_phi."""

    def __init__(
        self,
        f_nom: BlindFactualPredictor,
        r: int = 8,
        hidden_dim: int | None = None,
        beta: float = 0.95,
        jitter: float = 1e-6,
    ) -> None:
        super().__init__()
        self.__dict__["f_nom"] = f_nom
        self.z_dim = f_nom.z_dim
        self.a_dim = f_nom.a_dim
        self.in_dim = self.z_dim + self.a_dim
        self.r = r
        self.beta = float(beta)
        self.jitter = float(jitter)
        if hidden_dim is None:
            # Match NIGCWMCWMAdapter(hidden_dim=384) parameter count within < 2%
            hidden_dim = 204
        self.f_res = nn.Sequential(
            nn.Linear(self.in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, self.z_dim),
        )
        nn.init.zeros_(self.f_res[-1].weight)
        nn.init.zeros_(self.f_res[-1].bias)
        self.basis_net = nn.Sequential(
            nn.Linear(self.in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, self.z_dim * r),
        )
        nn.init.normal_(self.basis_net[-1].weight, mean=0.0, std=1e-2)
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

    def step(
        self,
        state: ALPaCAState,
        z_t: Tensor,
        a_t: Tensor,
        z_base_next: Tensor,
        z_next: Tensor,
    ) -> tuple[ALPaCAState, Tensor]:
        bsz = z_t.shape[0]
        eye = torch.eye(self.r, device=z_t.device, dtype=z_t.dtype)
        Lambda_tilde = self.beta * state.Lambda + (1.0 - self.beta) * self.gamma * eye
        L_tilde = self._cholesky(Lambda_tilde)
        u_tilde = torch.cholesky_solve((self.beta * state.h).unsqueeze(-1), L_tilde).squeeze(-1)

        scale = self.f_nom.disp_scale.to(device=z_t.device, dtype=z_t.dtype)
        x_norm = self.f_nom.normalize_inputs(z_t, a_t)
        target_res = (z_next - z_base_next) / scale
        f_r = self.f_res(x_norm)
        B_k = self.basis_net(x_norm).view(bsz, self.z_dim, self.r)
        sig_sq = self.sigma_sq

        pred_res = f_r + (B_k @ u_tilde.unsqueeze(-1)).squeeze(-1)
        e_k = target_res - pred_res
        BtB_scaled = (B_k.mT @ B_k) / sig_sq
        Lambda_k = Lambda_tilde + BtB_scaled
        L_k = self._cholesky(Lambda_k)
        bt_e = (B_k.mT @ e_k.unsqueeze(-1)).squeeze(-1) / sig_sq
        h_k = self.beta * state.h + bt_e + (BtB_scaled @ u_tilde.unsqueeze(-1)).squeeze(-1)
        inv_bt_e = torch.cholesky_solve(bt_e.unsqueeze(-1), L_k).squeeze(-1)
        u_hat_k = u_tilde + inv_bt_e

        quad = e_k.pow(2).sum(dim=-1) / sig_sq - (bt_e * inv_bt_e).sum(dim=-1)
        logdet_diff = 2.0 * (
            L_k.diagonal(dim1=-2, dim2=-1).log().sum(-1) - L_tilde.diagonal(dim1=-2, dim2=-1).log().sum(-1)
        )
        nll = 0.5 * (self.z_dim * sig_sq.log() + logdet_diff + quad.clamp(min=0.0))
        return ALPaCAState(u_hat=u_hat_k, h=h_k, Lambda=Lambda_k), nll

    def forward_sequence(
        self,
        z_seq: Tensor,
        act_seq: Tensor,
        z_base_seq: Tensor | None = None,
    ) -> tuple[Tensor, ALPaCAState]:
        if z_base_seq is None:
            with torch.no_grad():
                z_base_seq = self.f_nom(z_seq[:, :-1], act_seq)
        t_steps = act_seq.shape[1]
        state = self.init_state(z_seq.shape[0], z_seq.device, z_seq.dtype)
        losses = []
        for k in range(t_steps):
            state, step_loss = self.step(state, z_seq[:, k], act_seq[:, k], z_base_seq[:, k], z_seq[:, k + 1])
            losses.append(step_loss)
        return torch.stack(losses, dim=1).sum(dim=1).mean() / max(1, t_steps * self.z_dim), state

    def counterfactual_certificate(
        self,
        state: ALPaCAState,
        z_t: Tensor,
        a_query: Tensor,
        z_base_query: Tensor | None = None,
        *,
        compute_f1: bool = True,
    ) -> tuple[Tensor, Tensor, Tensor]:
        if z_base_query is None:
            with torch.no_grad():
                z_base_query = self.f_nom(z_t, a_query)
        bsz = z_t.shape[0]
        scale = self.f_nom.disp_scale.to(device=z_t.device, dtype=z_t.dtype)
        x_norm = self.f_nom.normalize_inputs(z_t, a_query)
        B_ap = self.basis_net(x_norm).view(bsz, self.z_dim, self.r)
        z_cf = z_base_query + scale * (self.f_res(x_norm) + (B_ap @ state.u_hat.unsqueeze(-1)).squeeze(-1))
        F2 = self.sigma_sq.expand(bsz)
        if not compute_f1:
            return z_cf, torch.zeros_like(F2), F2
        L_k = self._cholesky(state.Lambda)
        V = torch.linalg.solve_triangular(L_k, B_ap.mT, upper=False)
        F1 = V.pow(2).sum(dim=(-2, -1))
        return z_cf, F1, F2


class LeMemoireCWMAdapter(nn.Module):
    """Parameter-matched Appendix A (2611.38780) unsupervised set reader + zero-init residual on f_phi."""

    def __init__(
        self,
        f_nom: BlindFactualPredictor,
        hidden_dim: int | None = None,
        bottleneck_dim: int = 16,
    ) -> None:
        super().__init__()
        self.__dict__["f_nom"] = f_nom
        self.z_dim = f_nom.z_dim
        self.a_dim = f_nom.a_dim
        self.in_dim = self.z_dim + self.a_dim
        if hidden_dim is None:
            hidden_dim = 274
        row_dim = 3 * self.z_dim + self.a_dim  # (z_n_i, a_n_i, dz_n_i, surp_n_i)
        self.row_mlp = nn.Sequential(
            nn.Linear(row_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.attn_score = nn.Linear(hidden_dim, 1)
        self.e_empty = nn.Parameter(torch.zeros(hidden_dim))
        self.bottleneck = nn.Linear(hidden_dim, bottleneck_dim)
        self.cond_mlp = nn.Sequential(
            nn.Linear(bottleneck_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, self.z_dim),
        )
        self.res_net = nn.Sequential(
            nn.Linear(self.in_dim + self.z_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, self.z_dim),
        )
        nn.init.normal_(self.cond_mlp[-1].weight, mean=0.0, std=0.05)
        nn.init.zeros_(self.cond_mlp[-1].bias)
        nn.init.zeros_(self.res_net[-1].weight)
        nn.init.zeros_(self.res_net[-1].bias)

    def build_rows(self, z_pre: Tensor, act: Tensor, z_next: Tensor, z_base_next: Tensor) -> Tensor:
        """Build normalized memory rows (..., 3*z_dim + a_dim)."""
        scale = self.f_nom.disp_scale.to(device=z_pre.device, dtype=z_pre.dtype)
        x_norm = self.f_nom.normalize_inputs(z_pre, act)
        dz_norm = (z_next - z_pre) / scale
        surp_norm = (z_next - z_base_next) / scale
        return torch.cat([x_norm, dz_norm, surp_norm], dim=-1)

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

    def predict_next(
        self,
        z_t: Tensor,
        a_t: Tensor,
        e_hat: Tensor,
        z_base_next: Tensor | None = None,
    ) -> Tensor:
        if z_base_next is None:
            with torch.no_grad():
                z_base_next = self.f_nom(z_t, a_t)
        scale = self.f_nom.disp_scale.to(device=z_t.device, dtype=z_t.dtype)
        x_norm = self.f_nom.normalize_inputs(z_t, a_t)
        return z_base_next + scale * self.res_net(torch.cat([x_norm, e_hat], dim=-1))

    def batch_loss(
        self,
        z_q: Tensor,
        a_q: Tensor,
        z_next_q: Tensor,
        z_base_q: Tensor,
        mem_rows: Tensor,
        mem_mask: Tensor,
    ) -> Tensor:
        e_hat = self.read_memory(mem_rows, mem_mask)
        pred = self.predict_next(z_q, a_q, e_hat, z_base_next=z_base_q)
        scale = self.f_nom.disp_scale.to(device=z_q.device, dtype=z_q.dtype)
        return F.mse_loss((pred - z_next_q) / scale, torch.zeros_like(z_next_q))


class OracleCWMAdapter(nn.Module):
    """Privileged diagnostic Oracle conditioned on true disturbance (eps, lam, is_sat), zero-init at f_phi."""

    def __init__(
        self,
        f_nom: BlindFactualPredictor,
        c_dim: int = 3,
        hidden_dim: int = 386,
    ) -> None:
        super().__init__()
        self.__dict__["f_nom"] = f_nom
        self.z_dim = f_nom.z_dim
        self.a_dim = f_nom.a_dim
        self.in_dim = self.z_dim + self.a_dim
        self.head = _ResidualDeltaHeadCWM(self.in_dim, self.z_dim, c_dim, hidden_dim, zero_init_delta=True)

    def predict_next(
        self,
        z_t: Tensor,
        a_t: Tensor,
        c_true: Tensor,
        z_base_next: Tensor | None = None,
    ) -> Tensor:
        if z_base_next is None:
            with torch.no_grad():
                z_base_next = self.f_nom(z_t, a_t)
        scale = self.f_nom.disp_scale.to(device=z_t.device, dtype=z_t.dtype)
        x_norm = self.f_nom.normalize_inputs(z_t, a_t)
        return z_base_next + scale * self.head(x_norm, c_true)

    def batch_loss(
        self,
        z_t: Tensor,
        a_t: Tensor,
        z_next: Tensor,
        c_true: Tensor,
        z_base_next: Tensor,
    ) -> Tensor:
        pred = self.predict_next(z_t, a_t, c_true, z_base_next=z_base_next)
        scale = self.f_nom.disp_scale.to(device=z_t.device, dtype=z_t.dtype)
        return F.mse_loss((pred - z_next) / scale, torch.zeros_like(z_next))
