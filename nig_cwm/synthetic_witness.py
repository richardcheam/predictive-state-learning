"""2D synthetic stick-slip + hidden wall witness for Stage 0 NIG-CWM qualification."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

from .baselines import ALPaCABaseline, NominalPredictor
from .model import NIGCWM
from .whitening import LatentPreWhitener


@dataclass
class WitnessConfig:
    n_nominal_eps: int = 100
    n_train_eps: int = 400
    n_test_eps: int = 100
    ep_len: int = 20
    context_len: int = 15
    noise_std: float = 0.015
    r: int = 4
    hidden_dim: int = 64
    alpaca_hidden_dim: int = 67
    beta: float = 0.95
    epochs: int = 40
    batch_size: int = 64
    lr: float = 3e-3
    weight_decay: float = 1e-4
    grad_clip: float = 1.0


CANDIDATE_ACTIONS = torch.tensor(
    [
        [-1.3, 0.8],
        [-0.4, 0.8],
        [0.4, 0.8],
        [1.3, 0.8],
        [-1.3, -0.6],
        [-0.4, -0.6],
        [0.4, -0.6],
        [1.3, -0.6],
    ],
    dtype=torch.float32,
)


def step_stick_slip_wall(
    state: Tensor,
    action: Tensor,
    u1: Tensor,
    u2: Tensor,
    *,
    axis_swap: bool = False,
) -> Tensor:
    """Noise-free transition for 2D stick-slip (x) + hidden wall (b)."""
    eff_action = action.flip(-1) if axis_swap else action
    ax = eff_action[..., 0]
    ab = eff_action[..., 1]
    dx = torch.sign(ax) * (ax.abs() - u1).clamp(min=0.0)
    x_next = (state[..., 0] + 0.5 * dx).clamp(-2.5, 2.5)
    b_next = torch.minimum(state[..., 1] + 0.6 * ab, u2).clamp(-2.0, 2.0)
    return torch.stack([x_next, b_next], dim=-1)


def generate_episodes(
    n_eps: int,
    ep_len: int,
    generator: torch.Generator,
    *,
    nominal_only: bool = False,
    axis_swap: bool = False,
    noise_std: float = 0.015,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Generate (o_seq, a_seq, u1, u2) without exposing u1, u2 to models."""
    if nominal_only:
        u1 = torch.full((n_eps,), 0.55)
        u2 = torch.full((n_eps,), 0.70)
    else:
        u1 = 0.2 + 0.7 * torch.rand(n_eps, generator=generator)
        u2 = 0.2 + 1.0 * torch.rand(n_eps, generator=generator)

    o = torch.empty(n_eps, ep_len + 1, 2)
    o[:, 0, 0] = -1.0 + 2.0 * torch.rand(n_eps, generator=generator)
    o[:, 0, 1] = -0.5 + 1.0 * torch.rand(n_eps, generator=generator)

    ax = -1.5 + 3.0 * torch.rand(n_eps, ep_len, generator=generator)
    ab = -1.0 + 2.0 * torch.rand(n_eps, ep_len, generator=generator)
    a_seq = torch.stack([ax, ab], dim=-1)

    for k in range(ep_len):
        next_clean = step_stick_slip_wall(o[:, k], a_seq[:, k], u1, u2, axis_swap=axis_swap)
        noise = noise_std * torch.randn(n_eps, 2, generator=generator)
        o[:, k + 1] = next_clean + noise

    return o, a_seq, u1, u2


def compute_auroc(neg_scores: np.ndarray, pos_scores: np.ndarray) -> float:
    """Exact rank-based ROC-AUC for separating pos_scores (> neg_scores)."""
    scores = np.concatenate([neg_scores, pos_scores])
    labels = np.concatenate([np.zeros(len(neg_scores)), np.ones(len(pos_scores))])
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1, dtype=np.float64)
    sorted_scores = scores[order]
    i = 0
    while i < len(sorted_scores):
        j = i + 1
        while j < len(sorted_scores) and sorted_scores[j] == sorted_scores[i]:
            j += 1
        if j - i > 1:
            avg_rank = 0.5 * (i + 1 + j)
            ranks[order[i:j]] = avg_rank
        i = j
    n_pos = float(len(pos_scores))
    n_neg = float(len(neg_scores))
    sum_pos_ranks = ranks[labels == 1].sum()
    return float((sum_pos_ranks - n_pos * (n_pos + 1.0) / 2.0) / (n_pos * n_neg))


def paired_bootstrap_ci(
    diffs: np.ndarray,
    n_boot: int = 1000,
    seed: int = 0,
) -> dict[str, float]:
    """Mean and 95% paired bootstrap confidence interval."""
    rng = np.random.default_rng(seed)
    n = len(diffs)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diffs[idx].mean(axis=1)
    return {
        "mean": float(diffs.mean()),
        "ci_low": float(np.percentile(boot_means, 2.5)),
        "ci_high": float(np.percentile(boot_means, 97.5)),
    }


def _train_model(
    model: torch.nn.Module,
    z_train: Tensor,
    a_train: Tensor,
    cfg: WitnessConfig,
    seed: int,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    n_eps = z_train.shape[0]
    history: list[dict[str, float]] = []

    for epoch in range(cfg.epochs):
        perm = torch.randperm(n_eps)
        epoch_losses = []
        epoch_j_mean = []
        epoch_j_max = []
        for start in range(0, n_eps, cfg.batch_size):
            idx = perm[start : start + cfg.batch_size]
            opt.zero_grad(set_to_none=True)
            out = model.forward_sequence(z_train[idx], a_train[idx])
            if isinstance(model, NIGCWM):
                loss, _, traces = out
                epoch_j_mean.append(float(traces["j_norm"].mean()))
                epoch_j_max.append(float(traces["j_norm"].max()))
            elif isinstance(model, ALPaCABaseline):
                loss, _ = out
            else:
                loss = out
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss encountered at epoch {epoch}: {loss.item()}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
            epoch_losses.append(float(loss.item()))

        entry: dict[str, float] = {"epoch": float(epoch), "loss": float(np.mean(epoch_losses))}
        if isinstance(model, NIGCWM):
            entry["j_norm_mean"] = float(np.mean(epoch_j_mean))
            entry["j_norm_max"] = float(np.max(epoch_j_max))
            entry["gamma"] = float(model.gamma.item())
            entry["s_0"] = float(model.s_0.item())
        history.append(entry)

    return {
        "initial_loss": history[0]["loss"],
        "final_loss": history[-1]["loss"],
        "history": history,
    }


def run_single_seed(seed: int, cfg: WitnessConfig) -> dict[str, Any]:
    """Train all three models on one seed and evaluate counterfactuals + OOD AUROC."""
    gen = torch.Generator().manual_seed(10_000 + seed)
    o_nom, _, _, _ = generate_episodes(cfg.n_nominal_eps, cfg.ep_len, gen, nominal_only=True, noise_std=cfg.noise_std)
    whitener = LatentPreWhitener(dim=2).fit(o_nom)

    o_train, a_train, _, _ = generate_episodes(cfg.n_train_eps, cfg.ep_len, gen, noise_std=cfg.noise_std)
    o_in, a_in, u1_in, u2_in = generate_episodes(cfg.n_test_eps, cfg.ep_len, gen, noise_std=cfg.noise_std)
    o_ood, a_ood, _, _ = generate_episodes(cfg.n_test_eps, cfg.ep_len, gen, axis_swap=True, noise_std=cfg.noise_std)

    z_train = whitener(o_train)
    z_in = whitener(o_in)
    z_ood = whitener(o_ood)

    nig = NIGCWM(z_dim=2, a_dim=2, r=cfg.r, hidden_dim=cfg.hidden_dim, beta=cfg.beta)
    alpaca = ALPaCABaseline(z_dim=2, a_dim=2, r=cfg.r, hidden_dim=cfg.alpaca_hidden_dim, beta=cfg.beta)
    nominal = NominalPredictor(z_dim=2, a_dim=2, hidden_dim=cfg.hidden_dim)

    torch.manual_seed(seed)
    nig_train = _train_model(nig, z_train, a_train, cfg, seed)
    alpaca_train = _train_model(alpaca, z_train, a_train, cfg, seed)
    nom_train = _train_model(nominal, z_train, a_train, cfg, seed)

    nig.eval()
    alpaca.eval()
    nominal.eval()

    # Online filtering on context_len transitions (needs Jacobian grad inside no_grad-free call)
    k_ctx = cfg.context_len
    _, state_nig_in, _ = nig.forward_sequence(z_in[:, : k_ctx + 1], a_in[:, :k_ctx])
    _, state_nig_ood, _ = nig.forward_sequence(z_ood[:, : k_ctx + 1], a_ood[:, :k_ctx])
    with torch.no_grad():
        _, state_alp_in = alpaca.forward_sequence(z_in[:, : k_ctx + 1], a_in[:, :k_ctx])
        _, state_alp_ood = alpaca.forward_sequence(z_ood[:, : k_ctx + 1], a_ood[:, :k_ctx])

    # Evaluate 8 paired counterfactual branches from state o_in[:, k_ctx]
    n_test = z_in.shape[0]
    n_cand = CANDIDATE_ACTIONS.shape[0]
    o_k = o_in[:, k_ctx]
    z_k = z_in[:, k_ctx]

    nig_sq_errs = np.zeros((n_test, n_cand), dtype=np.float64)
    alp_sq_errs = np.zeros((n_test, n_cand), dtype=np.float64)
    nom_sq_errs = np.zeros((n_test, n_cand), dtype=np.float64)
    f1_vals = np.zeros((n_test, n_cand), dtype=np.float64)

    for c_idx in range(n_cand):
        a_cand = CANDIDATE_ACTIONS[c_idx].unsqueeze(0).expand(n_test, -1)
        o_gt = step_stick_slip_wall(o_k, a_cand, u1_in, u2_in, axis_swap=False)
        z_gt = whitener(o_gt)

        z_cf_nig, f1_c, _ = nig.counterfactual_certificate(state_nig_in, z_k, a_cand)
        with torch.no_grad():
            z_cf_alp, _, _ = alpaca.counterfactual_certificate(state_alp_in, z_k, a_cand)
            z_cf_nom = nominal(z_k, a_cand)

        nig_sq_errs[:, c_idx] = (z_cf_nig.detach() - z_gt).pow(2).mean(dim=-1).numpy()
        alp_sq_errs[:, c_idx] = (z_cf_alp - z_gt).pow(2).mean(dim=-1).numpy()
        nom_sq_errs[:, c_idx] = (z_cf_nom - z_gt).pow(2).mean(dim=-1).numpy()
        f1_vals[:, c_idx] = f1_c.detach().numpy()

    ep_mse_nig = nig_sq_errs.mean(axis=1)
    ep_mse_alp = alp_sq_errs.mean(axis=1)
    ep_mse_nom = nom_sq_errs.mean(axis=1)

    with torch.no_grad():
        _, _, f2_nig_in = nig.counterfactual_certificate(state_nig_in, z_k, CANDIDATE_ACTIONS[0].unsqueeze(0).expand(n_test, -1))
        _, _, f2_nig_ood = nig.counterfactual_certificate(state_nig_ood, z_ood[:, k_ctx], CANDIDATE_ACTIONS[0].unsqueeze(0).expand(n_test, -1))
        _, _, f2_alp_in = alpaca.counterfactual_certificate(state_alp_in, z_k, CANDIDATE_ACTIONS[0].unsqueeze(0).expand(n_test, -1))
        _, _, f2_alp_ood = alpaca.counterfactual_certificate(state_alp_ood, z_ood[:, k_ctx], CANDIDATE_ACTIONS[0].unsqueeze(0).expand(n_test, -1))

    auroc_nig = compute_auroc(f2_nig_in.numpy(), f2_nig_ood.numpy())
    auroc_alp = compute_auroc(f2_alp_in.numpy(), f2_alp_ood.numpy())

    # Factor 1 diagnostic: x-only context (ab=0) -> unprobed wall push (0, 0.9) vs probed x push (1.3, 0)
    a_x_only = torch.zeros(n_test, k_ctx, 2)
    a_x_only[:, :, 0] = -1.4 + 2.8 * torch.rand(n_test, k_ctx, generator=gen)
    o_x_only = torch.empty(n_test, k_ctx + 1, 2)
    o_x_only[:, 0] = o_in[:, 0]
    for k in range(k_ctx):
        o_x_only[:, k + 1] = step_stick_slip_wall(o_x_only[:, k], a_x_only[:, k], u1_in, u2_in) + cfg.noise_std * torch.randn(n_test, 2, generator=gen)
    z_x_only = whitener(o_x_only)
    _, state_x_only, _ = nig.forward_sequence(z_x_only, a_x_only)
    a_probe_x = torch.tensor([[1.3, 0.0]]).expand(n_test, -1)
    a_probe_b = torch.tensor([[0.0, 0.9]]).expand(n_test, -1)
    _, f1_probed_x, _ = nig.counterfactual_certificate(state_x_only, z_x_only[:, -1], a_probe_x)
    _, f1_unprobed_b, _ = nig.counterfactual_certificate(state_x_only, z_x_only[:, -1], a_probe_b)
    f1_auroc = compute_auroc(f1_probed_x.detach().numpy(), f1_unprobed_b.detach().numpy())

    return {
        "seed": seed,
        "param_counts": {
            "nig_cwm": sum(p.numel() for p in nig.parameters()),
            "alpaca": sum(p.numel() for p in alpaca.parameters()),
            "nominal": sum(p.numel() for p in nominal.parameters()),
        },
        "train": {
            "nig_initial_loss": nig_train["initial_loss"],
            "nig_final_loss": nig_train["final_loss"],
            "nig_final_j_norm_mean": nig_train["history"][-1]["j_norm_mean"],
            "nig_max_j_norm_ever": float(max(h["j_norm_max"] for h in nig_train["history"])),
            "nig_final_gamma": nig_train["history"][-1]["gamma"],
            "nig_final_s0": nig_train["history"][-1]["s_0"],
            "alpaca_initial_loss": alpaca_train["initial_loss"],
            "alpaca_final_loss": alpaca_train["final_loss"],
            "nominal_final_loss": nom_train["final_loss"],
        },
        "eval": {
            "mse_nig_mean": float(ep_mse_nig.mean()),
            "mse_alpaca_mean": float(ep_mse_alp.mean()),
            "mse_nominal_mean": float(ep_mse_nom.mean()),
            "auroc_f2_nig": auroc_nig,
            "auroc_f2_alpaca": auroc_alp,
            "f2_in_mean": float(f2_nig_in.mean()),
            "f2_ood_mean": float(f2_nig_ood.mean()),
            "auroc_f1_unprobed_vs_probed": f1_auroc,
            "f1_probed_x_mean": float(f1_probed_x.mean()),
            "f1_unprobed_b_mean": float(f1_unprobed_b.mean()),
        },
        "per_episode": {
            "mse_nig": ep_mse_nig.tolist(),
            "mse_alpaca": ep_mse_alp.tolist(),
            "mse_nominal": ep_mse_nom.tolist(),
        },
    }


def run_witness(seeds: list[int], cfg: WitnessConfig | None = None) -> dict[str, Any]:
    """Run multi-seed synthetic witness and compute paired 95% bootstrap CIs."""
    cfg = cfg or WitnessConfig()
    seed_results = [run_single_seed(s, cfg) for s in seeds]

    mse_nig_all = np.concatenate([np.array(r["per_episode"]["mse_nig"]) for r in seed_results])
    mse_alp_all = np.concatenate([np.array(r["per_episode"]["mse_alpaca"]) for r in seed_results])
    mse_nom_all = np.concatenate([np.array(r["per_episode"]["mse_nominal"]) for r in seed_results])

    diff_alp_minus_nig = mse_alp_all - mse_nig_all
    diff_nom_minus_nig = mse_nom_all - mse_nig_all

    rel_reduction_vs_alp = float((mse_alp_all.mean() - mse_nig_all.mean()) / mse_alp_all.mean())
    rel_reduction_vs_nom = float((mse_nom_all.mean() - mse_nig_all.mean()) / mse_nom_all.mean())

    summary = {
        "config": asdict(cfg),
        "seeds": seeds,
        "param_counts": seed_results[0]["param_counts"],
        "aggregate": {
            "mse_nig_mean": float(mse_nig_all.mean()),
            "mse_alpaca_mean": float(mse_alp_all.mean()),
            "mse_nominal_mean": float(mse_nom_all.mean()),
            "rel_reduction_vs_alpaca": rel_reduction_vs_alp,
            "rel_reduction_vs_nominal": rel_reduction_vs_nom,
            "paired_diff_alpaca_minus_nig": paired_bootstrap_ci(diff_alp_minus_nig),
            "paired_diff_nominal_minus_nig": paired_bootstrap_ci(diff_nom_minus_nig),
            "auroc_f2_nig_mean": float(np.mean([r["eval"]["auroc_f2_nig"] for r in seed_results])),
            "auroc_f2_nig_min": float(np.min([r["eval"]["auroc_f2_nig"] for r in seed_results])),
            "auroc_f2_alpaca_mean": float(np.mean([r["eval"]["auroc_f2_alpaca"] for r in seed_results])),
            "auroc_f1_mean": float(np.mean([r["eval"]["auroc_f1_unprobed_vs_probed"] for r in seed_results])),
            "max_j_norm_across_seeds": float(np.max([r["train"]["nig_max_j_norm_ever"] for r in seed_results])),
        },
        "per_seed": [{k: v for k, v in r.items() if k != "per_episode"} for r in seed_results],
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stage 0 synthetic stick-slip + hidden wall witness.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    result = run_witness(args.seeds)
    text = json.dumps(result, indent=2)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
