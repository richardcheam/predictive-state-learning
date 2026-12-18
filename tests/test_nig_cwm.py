"""Stage 0 automated mathematical, architectural, and synthetic witness tests for NIG-CWM."""

import pytest
import torch

from nig_cwm import LatentPreWhitener, NIGCWM
from nig_cwm.synthetic_witness import WitnessConfig, run_single_seed


@pytest.mark.parametrize("beta", [1.0, 0.95])
def test_woodbury_exactness(beta: float) -> None:
    """Verify O(r^3) Woodbury innovation q_k matches dense d x d form (< 1e-5) for d=64, r=8."""
    torch.manual_seed(42)
    d, r, batch = 64, 8, 6
    model = NIGCWM(z_dim=d, a_dim=4, r=r, hidden_dim=32, beta=beta, jitter=1e-7).double()
    state = model.init_state(batch, device=torch.device("cpu"), dtype=torch.float64)

    # Advance 2 steps so state.h and state.Lambda are non-trivial before measuring step 3.
    for _ in range(2):
        zk = torch.randn(batch, d, dtype=torch.float64)
        ak = torch.randn(batch, 4, dtype=torch.float64)
        zn = torch.randn(batch, d, dtype=torch.float64)
        state, _, _ = model.step(state, zk, ak, zn)

    z_k = torch.randn(batch, d, dtype=torch.float64)
    a_k = torch.randn(batch, 4, dtype=torch.float64)
    z_next = torch.randn(batch, d, dtype=torch.float64)

    eye_r = torch.eye(r, dtype=torch.float64)
    Lambda_tilde = beta * state.Lambda + (1.0 - beta) * model.gamma * eye_r
    L_tilde = model._cholesky(Lambda_tilde)
    u_tilde = torch.cholesky_solve((beta * state.h).unsqueeze(-1), L_tilde).squeeze(-1)
    e_k = z_next - model.predictor(z_k, a_k, u_tilde)

    _, step_loss, info = model.step(state, z_k, a_k, z_next)
    J_k = info["J_k"]
    q_woodbury = info["q_k"]

    # Dense d x d reference: e_k^T (I_d + J_k Lambda_tilde^{-1} J_k^T)^{-1} e_k
    eye_d = torch.eye(d, dtype=torch.float64)
    Lambda_tilde_inv = torch.linalg.inv(0.5 * (Lambda_tilde + Lambda_tilde.mT))
    S_dense = eye_d + J_k @ Lambda_tilde_inv @ J_k.mT
    q_dense = (e_k * torch.linalg.solve(S_dense, e_k.unsqueeze(-1)).squeeze(-1)).sum(dim=-1)
    max_err = float((q_woodbury - q_dense).abs().max().item())
    assert max_err < 1e-5, f"Woodbury error {max_err} exceeded 1e-5"

    # Also verify Matrix Determinant Lemma: logdet(Lambda_k) - logdet(Lambda_tilde) == logdet(S_dense)
    logdet_woodbury = torch.linalg.slogdet(info["Lambda_k"]).logabsdet - torch.linalg.slogdet(info["Lambda_tilde"]).logabsdet
    logdet_dense = torch.linalg.slogdet(S_dense).logabsdet
    assert float((logdet_woodbury - logdet_dense).abs().max().item()) < 1e-4
    assert torch.isfinite(step_loss).all()


@pytest.mark.parametrize("r", [4, 8])
def test_zero_knob_identity(r: int) -> None:
    """Assert ||Delta_phi(z, a, 0)||_inf == 0 identically."""
    torch.manual_seed(7)
    model = NIGCWM(z_dim=16, a_dim=3, r=r, hidden_dim=48)
    z = torch.randn(12, 16)
    a = torch.randn(12, 3)
    u_zero = torch.zeros(12, r)

    delta_zero = model.predictor.delta(z, a, u_zero)
    assert float(delta_zero.abs().max().item()) == 0.0
    assert torch.equal(model.predictor(z, a, u_zero), model.predictor.f_nominal(z, a))

    # Verify Delta_phi is non-trivial for non-zero u
    u_nonzero = torch.randn(12, r)
    assert float(model.predictor.delta(z, a, u_nonzero).abs().max().item()) > 0.0


def test_pre_whitener_nominal_stats() -> None:
    """Verify LatentPreWhitener maps nominal rollouts to ~0 mean, ~I covariance deterministically."""
    torch.manual_seed(11)
    d = 8
    A = torch.randn(d, d)
    x = torch.randn(2000, d) @ A.T + torch.linspace(-2.0, 2.0, d)
    whitener = LatentPreWhitener(dim=d, eps_w=1e-6).fit(x)
    z = whitener(x)
    mean_err = float(z.mean(dim=0).abs().max().item())
    cov = (z.T @ z) / (z.shape[0] - 1)
    cov_err = float((cov - torch.eye(d)).abs().max().item())
    assert mean_err < 1e-5
    assert cov_err < 1e-2
    assert torch.allclose(whitener.unwhiten(z), x, atol=1e-4)


@pytest.mark.parametrize("beta", [0.95, 1.0])
def test_gradient_flow_nig_eb(beta: float) -> None:
    """Verify finite L_NIG-EB and non-zero gradients through vmap(jacfwd) to all parameters."""
    torch.manual_seed(19)
    model = NIGCWM(z_dim=6, a_dim=2, r=4, hidden_dim=32, beta=beta)
    z_seq = torch.randn(4, 7, 6)
    a_seq = torch.randn(4, 6, 2)
    loss, _, traces = model.forward_sequence(z_seq, a_seq)
    assert torch.isfinite(loss)
    assert torch.isfinite(traces["sigma_hat_sq"]).all()
    assert torch.isfinite(traces["j_norm"]).all()

    loss.backward()
    for name, param in model.named_parameters():
        assert param.grad is not None, f"Missing gradient for {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite gradient for {name}"
        assert float(param.grad.abs().sum().item()) > 0.0, f"Zero gradient for {name}"


def test_two_factor_certificate_monotonicity() -> None:
    """Verify F1 >= 0, F2 > 0, and F1 drops after probing matching direction."""
    torch.manual_seed(23)
    model = NIGCWM(z_dim=4, a_dim=2, r=4, hidden_dim=32, beta=1.0)
    state0 = model.init_state(1, device=torch.device("cpu"), dtype=torch.float32)
    z0 = torch.randn(1, 4)
    a_probe = torch.tensor([[1.0, 0.0]])
    a_other = torch.tensor([[0.0, 1.0]])

    _, f1_before, f2_before = model.counterfactual_certificate(state0, z0, a_probe)
    assert float(f1_before.item()) >= 0.0
    assert float(f2_before.item()) > 0.0

    state1 = state0
    for _ in range(5):
        z_next = model.predictor(z0, a_probe, torch.zeros(1, 4)) + 0.01 * torch.randn(1, 4)
        state1, _, _ = model.step(state1, z0, a_probe, z_next)

    _, f1_after_probe, _ = model.counterfactual_certificate(state1, z0, a_probe)
    _, f1_after_other, _ = model.counterfactual_certificate(state1, z0, a_other)
    assert float(f1_after_probe.item()) < float(f1_before.item())
    assert torch.isfinite(f1_after_other)


def test_synthetic_witness_stage0_gate() -> None:
    """Verify Stage 0 synthetic stick-slip + hidden wall witness gates on seed 0."""
    cfg = WitnessConfig(epochs=25)
    res = run_single_seed(seed=0, cfg=cfg)
    assert res["train"]["nig_final_loss"] < res["train"]["nig_initial_loss"]
    assert res["train"]["nig_max_j_norm_ever"] < 100.0
    assert res["eval"]["auroc_f2_nig"] > 0.90, f"Factor 2 AUROC {res['eval']['auroc_f2_nig']} <= 0.90"
    assert res["eval"]["mse_nig_mean"] < res["eval"]["mse_alpaca_mean"], (
        f"NIG-CWM MSE {res['eval']['mse_nig_mean']} did not beat ALPaCA {res['eval']['mse_alpaca_mean']}"
    )
