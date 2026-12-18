"""Pure NumPy/PyTorch alignment, within-trajectory quotient whitening, orthogonal subspace clamping & bootstrap metrics."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from torch import Tensor


def _normalize_np(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    return arr / np.maximum(np.linalg.norm(arr, axis=-1, keepdims=True), eps)


def parse_physics_parameter(text: str) -> tuple[str | None, float]:
    """Parse system family and primary log10 continuous parameter (Ra for RB, Re for SF, t_cool for TRL)."""
    s = str(text)
    low = s.lower()

    def _extract_num(pattern: str) -> float:
        m = re.search(pattern, s, flags=re.IGNORECASE)
        if not m:
            return float("nan")
        val_str = m.group(1).replace(",", "").strip()
        # Handle 10^8 or 5 x 10^4 or 1e9
        m_pow = re.match(r"([0-9]+(?:\.[0-9]+)?)\s*[x×\*]\s*10\^\{?(-?[0-9]+(?:\.[0-9]+)?)\}?", val_str)
        if m_pow:
            return float(np.log10(float(m_pow.group(1))) + float(m_pow.group(2)))
        m_ten = re.match(r"10\^\{?(-?[0-9]+(?:\.[0-9]+)?)\}?", val_str)
        if m_ten:
            return float(m_ten.group(1))
        val = float(val_str)
        return float(np.log10(val)) if val > 0.0 else float("nan")

    if "rayleigh" in low or "bénard" in low or "benard" in low:
        num = _extract_num(
            r"(?:Rayleigh number(?:\s+of)?|Ra\s*=)\s*((?:[0-9]+(?:\.[0-9]+)?\s*[x×\*]\s*)?10\^\{?-?[0-9.]+\}?|[0-9]+(?:,[0-9]{3})*(?:\.[0-9]+)?(?:e[+-]?[0-9]+)?)"
        )
        return ("rayleigh_benard", num)
    if "shear" in low or "reynolds" in low:
        num = _extract_num(
            r"(?:Reynolds number(?:\s+of)?|Re\s*=)\s*((?:[0-9]+(?:\.[0-9]+)?\s*[x×\*]\s*)?10\^\{?-?[0-9.]+\}?|[0-9]+(?:,[0-9]{3})*(?:\.[0-9]+)?(?:e[+-]?[0-9]+)?)"
        )
        return ("shear_flow", num)
    if "radiative" in low or "t_cool" in low or "cooling time" in low:
        num = _extract_num(
            r"(?:t_cool\s*=|cooling time(?:\s+of)?(?:\s+t_cool\s*=)?)\s*([0-9]+(?:\.[0-9]+)?(?:e[+-]?[0-9]+)?)"
        )
        return ("turbulent_radiative_layer_2D", num)
    return (None, float("nan"))


def ridge_kernel_eval(Zk: np.ndarray, Zq: np.ndarray, E: np.ndarray, gamma: float) -> np.ndarray:
    """Exact platonic_reasoning.py linear kernel ridge evaluation."""
    Zk64 = np.asarray(Zk, dtype=np.float64)
    Zq64 = np.asarray(Zq, dtype=np.float64)
    E64 = np.asarray(E, dtype=np.float64)
    d = max(1, Zk64.shape[1])
    K = (Zk64 @ Zk64.T) / d
    kq = (Zq64 @ Zk64.T) / d
    lam = float(gamma) * float(np.trace(K)) / max(1, len(K))
    alpha = np.linalg.solve(K + lam * np.eye(len(K), dtype=np.float64), E64)
    return kq @ alpha


def fit_ridge_bridge(
    A_train: np.ndarray,
    E_train: np.ndarray,
    corpus_mean: np.ndarray,
    corpus_scale: float,
    gamma: float = 1.0,
) -> dict[str, Any]:
    """Fit exact Platonic Reasoning standardized linear kernel ridge bridge A -> text JEPA."""
    A64 = np.asarray(A_train, dtype=np.float64)
    E64 = np.asarray(E_train, dtype=np.float64)
    mu_a = A64.mean(axis=0)
    sd_a = np.maximum(A64.std(axis=0), 1e-8)
    Zk = (A64 - mu_a) / sd_a
    d = max(1, Zk.shape[1])
    K = (Zk @ Zk.T) / d
    lam = float(gamma) * float(np.trace(K)) / max(1, len(K))
    alpha = np.linalg.solve(K + lam * np.eye(len(K), dtype=np.float64), E64)
    return {
        "Zk": Zk,
        "E": E64,
        "alpha": alpha,
        "mu_a": mu_a,
        "sd_a": sd_a,
        "mu": np.asarray(corpus_mean, dtype=np.float64),
        "scale": float(corpus_scale),
        "gamma": float(gamma),
    }


def predict_ridge_bridge(bridge: dict[str, Any], A_query: np.ndarray) -> np.ndarray:
    """Evaluate ridge bridge matching RidgeMap.__call__: mu + normalize(ridge(...)) * scale."""
    Zq = (np.asarray(A_query, dtype=np.float64) - bridge["mu_a"]) / bridge["sd_a"]
    d = max(1, Zq.shape[1])
    kq = (Zq @ bridge["Zk"].T) / d
    raw = kq @ bridge["alpha"]
    return bridge["mu"] + _normalize_np(raw) * bridge["scale"]


def fit_direct_param_ridge(
    X_train: np.ndarray,
    y_train: np.ndarray,
    group_ids: np.ndarray | None = None,
    gammas: tuple[float, ...] = (1e-2, 1e-1, 1.0, 10.0, 100.0),
) -> dict[str, Any]:
    """100-shot direct supervised ridge X -> scalar theta with 5-fold CV strictly inside training pairs."""
    X64 = np.asarray(X_train, dtype=np.float64)
    y64 = np.asarray(y_train, dtype=np.float64).reshape(-1, 1)
    n = len(X64)
    folds = _make_group_folds(n, group_ids, n_folds=5)

    best_g = float(gammas[0])
    best_mse = float("inf")
    for g in gammas:
        sq_errs = []
        for tr_idx, va_idx in folds:
            mu_x = X64[tr_idx].mean(0)
            sd_x = np.maximum(X64[tr_idx].std(0), 1e-8)
            mu_y = y64[tr_idx].mean(0)
            Ztr = (X64[tr_idx] - mu_x) / sd_x
            Zva = (X64[va_idx] - mu_x) / sd_x
            pred_va = mu_y + ridge_kernel_eval(Ztr, Zva, y64[tr_idx] - mu_y, float(g))
            sq_errs.append(np.square(pred_va - y64[va_idx]))
        mse = float(np.mean(np.concatenate(sq_errs, axis=0)))
        if mse < best_mse:
            best_mse = mse
            best_g = float(g)

    mu_x = X64.mean(0)
    sd_x = np.maximum(X64.std(0), 1e-8)
    mu_y = y64.mean(0)
    Z = (X64 - mu_x) / sd_x
    d = max(1, Z.shape[1])
    K = (Z @ Z.T) / d
    lam = best_g * float(np.trace(K)) / max(1, n)
    alpha = np.linalg.solve(K + lam * np.eye(n, dtype=np.float64), y64 - mu_y)
    return {
        "Z": Z,
        "alpha": alpha,
        "mu_x": mu_x,
        "sd_x": sd_x,
        "mu_y": float(mu_y[0]),
        "gamma": best_g,
        "cv_mse": best_mse,
    }


def predict_direct_param_ridge(model: dict[str, Any], X_query: np.ndarray) -> np.ndarray:
    Zq = (np.asarray(X_query, dtype=np.float64) - model["mu_x"]) / model["sd_x"]
    d = max(1, Zq.shape[1])
    return model["mu_y"] + (((Zq @ model["Z"].T) / d) @ model["alpha"]).ravel()


def _make_group_folds(n: int, group_ids: np.ndarray | None, n_folds: int = 5) -> list[tuple[np.ndarray, np.ndarray]]:
    idx_all = np.arange(n)
    if group_ids is None:
        splits = np.array_split(idx_all, min(n_folds, n))
        return [(np.setdiff1d(idx_all, sp), sp) for sp in splits if len(sp) > 0]
    uniq = np.unique(group_ids)
    rng = np.random.default_rng(0)
    uniq_perm = rng.permutation(uniq)
    g_splits = np.array_split(uniq_perm, min(n_folds, len(uniq_perm)))
    folds = []
    for gs in g_splits:
        va_mask = np.isin(group_ids, gs)
        va = idx_all[va_mask]
        tr = idx_all[~va_mask]
        if len(va) > 0 and len(tr) > 0:
            folds.append((tr, va))
    return folds or [(idx_all[:-1], idx_all[-1:])]


def compute_within_covariance(traj_features: np.ndarray) -> np.ndarray:
    """Compute Sigma_within = E_i[Cov_t(u_t^{(i)})] across unlabeled train trajectories (N_traj, W, D)."""
    U = np.asarray(traj_features, dtype=np.float64)
    if U.ndim != 3:
        raise ValueError(f"Expected (N_traj, W, D), got {U.shape}")
    _, w, d = U.shape
    if w < 2:
        raise ValueError("Need at least 2 windows per trajectory for within-trajectory covariance")
    centered = U - U.mean(axis=1, keepdims=True)
    # Pooled unbiased within-trajectory covariance N_traj * (W - 1) dof
    flat = centered.reshape(-1, d)
    denom = float(U.shape[0] * (w - 1))
    sigma = (flat.T @ flat) / max(denom, 1.0)
    return 0.5 * (sigma + sigma.T)


def fit_quotient_whitener(sigma_within: np.ndarray, lam: float) -> np.ndarray:
    """Compute symmetric PSD (Sigma_within + lam * I)^{-1/2} in float64."""
    S = np.asarray(sigma_within, dtype=np.float64)
    S = 0.5 * (S + S.T)
    vals, vecs = np.linalg.eigh(S)
    vals_reg = np.maximum(vals + float(lam), 1e-8)
    inv_sqrt = 1.0 / np.sqrt(vals_reg)
    W = (vecs * inv_sqrt[None, :]) @ vecs.T
    return 0.5 * (W + W.T)


def select_quotient_lambda_cv(
    traj_features_train: np.ndarray,
    X_raw_train: np.ndarray,
    E_train: np.ndarray,
    corpus_mean: np.ndarray,
    corpus_scale: float,
    train_group_ids: np.ndarray,
    lambdas: tuple[float, ...] = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0),
    gamma: float = 1.0,
) -> tuple[float, np.ndarray, dict[str, float]]:
    """Sweep lambda strictly on a CV split of the 100 training pairs (zero test leakage)."""
    X64 = np.asarray(X_raw_train, dtype=np.float64)
    E64 = np.asarray(E_train, dtype=np.float64)
    sigma_within = compute_within_covariance(traj_features_train)
    folds = _make_group_folds(len(X64), train_group_ids, n_folds=5)

    target_dirs = _normalize_np(E64 - np.asarray(corpus_mean, dtype=np.float64))
    cv_scores: dict[str, float] = {}
    best_lam = float(lambdas[0])
    best_cos = -float("inf")

    for lam in lambdas:
        W_wh = fit_quotient_whitener(sigma_within, float(lam))
        X_q = X64 @ W_wh
        cos_all = []
        for tr_idx, va_idx in folds:
            br = fit_ridge_bridge(X_q[tr_idx], E64[tr_idx], corpus_mean, corpus_scale, gamma=gamma)
            e_pred = predict_ridge_bridge(br, X_q[va_idx])
            pred_dirs = _normalize_np(e_pred - np.asarray(corpus_mean, dtype=np.float64))
            cos_all.extend(np.sum(pred_dirs * target_dirs[va_idx], axis=-1).tolist())
        mean_cos = float(np.mean(cos_all))
        cv_scores[str(lam)] = mean_cos
        if mean_cos > best_cos:
            best_cos = mean_cos
            best_lam = float(lam)

    W_best = fit_quotient_whitener(sigma_within, best_lam)
    return best_lam, W_best, cv_scores


def retrieval_parameter_predictions(
    pred_embeddings: np.ndarray,
    corpus_dirs: np.ndarray,
    corpus_mean: np.ndarray,
    corpus_params: np.ndarray,
    corpus_systems: list[str],
    query_systems: list[str],
    top_k: int = 5,
    temp: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    """Predict log10(theta) via nearest-neighbor corpus retrieval (restricted to matching/ID corpus)."""
    pred_dirs = _normalize_np(np.asarray(pred_embeddings, dtype=np.float64) - corpus_mean)
    sims = pred_dirs @ corpus_dirs.T  # (N_q, M_corpus)
    sys_arr = np.asarray(corpus_systems)
    c_params = np.asarray(corpus_params, dtype=np.float64)

    top1 = np.zeros(len(pred_dirs), dtype=np.float64)
    topk_w = np.zeros(len(pred_dirs), dtype=np.float64)
    for i, qs in enumerate(query_systems):
        # Restrict retrieval to same family (in-domain test) or valid numeric rows
        mask = (sys_arr == qs) & np.isfinite(c_params)
        idx = np.flatnonzero(mask)
        if len(idx) == 0:
            idx = np.flatnonzero(np.isfinite(c_params))
        s_i = sims[i, idx]
        order = np.argsort(-s_i)
        k_use = min(top_k, len(order))
        best = order[:k_use]
        top1[i] = c_params[idx[best[0]]]
        w = np.exp((s_i[best] - s_i[best[0]]) / max(temp, 1e-4))
        w = w / np.sum(w)
        topk_w[i] = float(np.sum(w * c_params[idx[best]]))
    return top1, topk_w


def fit_parameter_subspace(
    E_train: np.ndarray,
    S_train: np.ndarray,
    rank: int,
    gammas: tuple[float, ...] = (1e-2, 1e-1, 1.0, 10.0, 100.0),
    group_ids: np.ndarray | None = None,
) -> dict[str, Any]:
    """Fit ridge W_inv: E_L(h) [384] -> s [1408] on 100 train pairs and extract top-r SVD basis U_Theta."""
    E64 = np.asarray(E_train, dtype=np.float64)
    S64 = np.asarray(S_train, dtype=np.float64)
    n, d_s = S64.shape
    folds = _make_group_folds(n, group_ids, n_folds=5)

    best_g = float(gammas[0])
    best_mse = float("inf")
    for g in gammas:
        sq = []
        for tr_idx, va_idx in folds:
            mu_e = E64[tr_idx].mean(0)
            sd_e = np.maximum(E64[tr_idx].std(0), 1e-8)
            mu_s = S64[tr_idx].mean(0)
            Ze_tr = (E64[tr_idx] - mu_e) / sd_e
            Ze_va = (E64[va_idx] - mu_e) / sd_e
            pred_s = mu_s + ridge_kernel_eval(Ze_tr, Ze_va, S64[tr_idx] - mu_s, float(g))
            sq.append(np.square(pred_s - S64[va_idx]))
        mse = float(np.mean(np.concatenate(sq, axis=0)))
        if mse < best_mse:
            best_mse = mse
            best_g = float(g)

    mu_e = E64.mean(0)
    sd_e = np.maximum(E64.std(0), 1e-8)
    mu_s = S64.mean(0)
    Ze = (E64 - mu_e) / sd_e
    d_e = max(1, Ze.shape[1])
    K = (Ze @ Ze.T) / d_e
    lam = best_g * float(np.trace(K)) / max(1, n)
    alpha = np.linalg.solve(K + lam * np.eye(n, dtype=np.float64), S64 - mu_s)
    S_fit = mu_s + K @ alpha

    # Top-r orthonormal parameter subspace basis U_Theta in R^{1408 x r} via SVD of centered predicted s
    S_centered = S_fit - S_fit.mean(axis=0, keepdims=True)
    _, svals, vt = np.linalg.svd(S_centered, full_matrices=False)
    r_use = min(int(rank), vt.shape[0], d_s)
    U_theta = vt[:r_use].T  # (d_s, r_use)
    P_theta = U_theta @ U_theta.T
    P_theta = 0.5 * (P_theta + P_theta.T)

    return {
        "U_theta": U_theta.astype(np.float32),
        "P_theta": P_theta.astype(np.float32),
        "singular_values": svals[:r_use].tolist(),
        "Ze": Ze,
        "alpha": alpha,
        "mu_e": mu_e,
        "sd_e": sd_e,
        "mu_s": mu_s,
        "gamma_inv": best_g,
        "cv_mse": best_mse,
        "rank": r_use,
    }


def project_text_to_subspace(subspace: dict[str, Any], E_cand: np.ndarray) -> np.ndarray:
    """Map candidate text embeddings E_L(h_j) -> s_Theta(h_j) = P_Theta @ W_inv(E_L(h_j))."""
    Zq = (np.asarray(E_cand, dtype=np.float64) - subspace["mu_e"]) / subspace["sd_e"]
    d_e = max(1, Zq.shape[1])
    s_raw = subspace["mu_s"] + ((Zq @ subspace["Ze"].T) / d_e) @ subspace["alpha"]
    P64 = np.asarray(subspace["P_theta"], dtype=np.float64)
    return (s_raw @ P64).astype(np.float32)


def clamp_hidden_state(s_tensor: Tensor, P_theta: Tensor, s_theta_h: Tensor, channel_dim: int = 2) -> Tensor:
    """Apply exact Orthogonal Subspace Clamping along channel axis:

        s_clamped(h) = (I - P_Theta) @ s + s_Theta(h)
    """
    dev, dt = s_tensor.device, s_tensor.dtype
    P = P_theta.to(device=dev, dtype=dt)
    s_h = s_theta_h.to(device=dev, dtype=dt)
    # Reshape P_Theta and s_Theta(h) for clean einsum regardless of spatial dimensions
    s_perm = s_tensor.movedim(channel_dim, -1)  # (..., C)
    s_proj = torch.matmul(s_perm, P)
    # Align batch dim B (axis 1 when [T, B, C, ...]) with s_h of shape (C,) or (B, C)
    if s_h.ndim == 1:
        s_h_exp = s_h.view(*([1] * (s_perm.ndim - 1)), s_h.shape[-1])
    elif s_h.ndim == 2 and s_tensor.ndim >= 2:
        # s_h: (B, C) -> (1, B, 1, ..., C) after movedim(channel_dim, -1)
        shape_list = [1] * s_perm.ndim
        b_idx = 1 if channel_dim != 1 else 0
        shape_list[b_idx] = s_h.shape[0]
        shape_list[-1] = s_h.shape[1]
        s_h_exp = s_h.view(*shape_list)
    else:
        raise ValueError(f"Unsupported s_theta_h shape {tuple(s_h.shape)} for hidden shape {tuple(s_tensor.shape)}")
    clamped = (s_perm - s_proj) + s_h_exp
    return clamped.movedim(-1, channel_dim)


def compute_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    sse = float(np.sum((yt - yp) ** 2))
    sst = float(np.sum((yt - yt.mean()) ** 2))
    return float(1.0 - sse / max(sst, 1e-12))


def bootstrap_paired_r2_diff(
    y_true: np.ndarray,
    y_pred_a: np.ndarray,
    y_pred_b: np.ndarray,
    n_boot: int = 2000,
    seed: int = 0,
) -> dict[str, float]:
    """Paired bootstrap CI for R^2(a) - R^2(b)."""
    yt = np.asarray(y_true, dtype=np.float64)
    ya = np.asarray(y_pred_a, dtype=np.float64)
    yb = np.asarray(y_pred_b, dtype=np.float64)
    n = len(yt)
    r2_a = compute_r2(yt, ya)
    r2_b = compute_r2(yt, yb)
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        diffs[i] = compute_r2(yt[idx], ya[idx]) - compute_r2(yt[idx], yb[idx])
    return {
        "r2_a": r2_a,
        "r2_b": r2_b,
        "diff": float(r2_a - r2_b),
        "ci95_lo": float(np.quantile(diffs, 0.025)),
        "ci95_hi": float(np.quantile(diffs, 0.975)),
    }


def compute_spearman_monotonicity(
    errors_grid: np.ndarray,
    param_dists: np.ndarray,
    n_boot: int = 2000,
    seed: int = 0,
) -> dict[str, Any]:
    """Compute per-trajectory Spearman correlation between rollout error E(h_j) and |theta_j - theta_true|."""
    err = np.asarray(errors_grid, dtype=np.float64)
    dist = np.asarray(param_dists, dtype=np.float64)
    n = err.shape[0]
    rhos = np.zeros(n, dtype=np.float64)
    argmin_errs = np.zeros(n, dtype=np.float64)
    for i in range(n):
        r = spearmanr(err[i], dist[i]).statistic
        rhos[i] = 0.0 if (r is None or not np.isfinite(r)) else float(r)
        argmin_errs[i] = float(dist[i, int(np.argmin(err[i]))])
    rng = np.random.default_rng(seed)
    boots = np.array([rhos[rng.integers(0, n, size=n)].mean() for _ in range(n_boot)], dtype=np.float64)
    return {
        "mean_rho": float(rhos.mean()),
        "median_rho": float(np.median(rhos)),
        "ci95_lo": float(np.quantile(boots, 0.025)),
        "ci95_hi": float(np.quantile(boots, 0.975)),
        "mean_argmin_abs_dist": float(argmin_errs.mean()),
        "per_traj_rho": rhos.tolist(),
    }


def compute_ood_auroc_with_ci(
    id_scores: np.ndarray,
    ood_scores: np.ndarray,
    baseline_id: np.ndarray | None = None,
    baseline_ood: np.ndarray | None = None,
    n_boot: int = 2000,
    seed: int = 0,
) -> dict[str, float]:
    """AUROC with 95% bootstrap CI (higher score = more OOD)."""
    id_s = np.asarray(id_scores, dtype=np.float64)
    ood_s = np.asarray(ood_scores, dtype=np.float64)
    y = np.concatenate([np.zeros(len(id_s)), np.ones(len(ood_s))])
    auroc = float(roc_auc_score(y, np.concatenate([id_s, ood_s])))

    rng = np.random.default_rng(seed)
    b_auroc = np.empty(n_boot, dtype=np.float64)
    b_diff = np.empty(n_boot, dtype=np.float64)
    has_base = baseline_id is not None and baseline_ood is not None
    if has_base:
        bid = np.asarray(baseline_id, dtype=np.float64)
        bood = np.asarray(baseline_ood, dtype=np.float64)
        base_auroc = float(roc_auc_score(y, np.concatenate([bid, bood])))
    else:
        base_auroc = float("nan")

    for k in range(n_boot):
        i_idx = rng.integers(0, len(id_s), size=len(id_s))
        o_idx = rng.integers(0, len(ood_s), size=len(ood_s))
        ak = float(roc_auc_score(y, np.concatenate([id_s[i_idx], ood_s[o_idx]])))
        b_auroc[k] = ak
        if has_base:
            bk = float(roc_auc_score(y, np.concatenate([bid[i_idx], bood[o_idx]])))
            b_diff[k] = ak - bk

    out = {
        "auroc": auroc,
        "ci95_lo": float(np.quantile(b_auroc, 0.025)),
        "ci95_hi": float(np.quantile(b_auroc, 0.975)),
    }
    if has_base:
        out["baseline_auroc"] = base_auroc
        out["gain_vs_baseline"] = float(auroc - base_auroc)
        out["gain_ci95_lo"] = float(np.quantile(b_diff, 0.025))
        out["gain_ci95_hi"] = float(np.quantile(b_diff, 0.975))
    return out
