"""Fast local CPU tests for Choice 2 Fixed AP-WM Probe (quotient alignment, orthogonal clamping, mock E2E)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from ap_wm.methods import (
    clamp_hidden_state,
    compute_ood_auroc_with_ci,
    compute_r2,
    compute_spearman_monotonicity,
    fit_parameter_subspace,
    fit_ridge_bridge,
    parse_physics_parameter,
    predict_ridge_bridge,
    project_text_to_subspace,
    select_quotient_lambda_cv,
)
from ap_wm.run_ap_wm_probe import APWMConfig, run_ap_wm_probe


def test_parse_physics_parameter_and_ridge_parity() -> None:
    assert parse_physics_parameter("Rayleigh number 10^8 and Prandtl number 1.") == ("rayleigh_benard", 8.0)
    fam, val = parse_physics_parameter("Two-dimensional Rayleigh-Bénard convection at Rayleigh number 3.162e+06.")
    assert fam == "rayleigh_benard" and abs(val - 6.5) < 1e-3
    assert parse_physics_parameter("Reynolds number 100,000, Schmidt number 0.2.") == ("shear_flow", 5.0)
    fam_sf, val_sf = parse_physics_parameter("Reynolds number 5 × 10^4, Schmidt number 5.")
    assert fam_sf == "shear_flow" and abs(val_sf - np.log10(5e4)) < 1e-6
    fam_t, val_t = parse_physics_parameter("turbulent radiative layer has t_cool = 0.56")
    assert fam_t == "turbulent_radiative_layer_2D" and abs(val_t - np.log10(0.56)) < 1e-6

    rng = np.random.default_rng(7)
    A_tr = rng.standard_normal((24, 32))
    E_tr = rng.standard_normal((24, 16))
    mu_c = rng.standard_normal(16)
    br = fit_ridge_bridge(A_tr, E_tr, mu_c, 2.5, gamma=1.0)
    A_q = rng.standard_normal((5, 32))
    out = predict_ridge_bridge(br, A_q)
    # Match RidgeMap formula explicitly
    Zq = (A_q - br["mu_a"]) / br["sd_a"]
    K = (br["Zk"] @ br["Zk"].T) / 32.0
    lam = 1.0 * np.trace(K) / 24.0
    raw = ((Zq @ br["Zk"].T) / 32.0) @ np.linalg.solve(K + lam * np.eye(24), E_tr)
    ref = mu_c + (raw / np.linalg.norm(raw, axis=-1, keepdims=True)) * 2.5
    assert np.allclose(out, ref, atol=1e-10)


def test_quotient_whitener_removes_within_trajectory_nuisance() -> None:
    rng = np.random.default_rng(11)
    n_tr, w, d_theta, d_nuis = 30, 4, 3, 45
    d_tot = d_theta + d_nuis
    # Random orthogonal rotation mixing parameter and high-variance within-trajectory nuisance dims
    Q, _ = np.linalg.qr(rng.standard_normal((d_tot, d_tot)))
    theta_tr = rng.uniform(-2.0, 2.0, (n_tr, d_theta))
    W_true = rng.standard_normal((d_theta, 12))
    traj_u = np.zeros((n_tr, w, d_tot))
    for i in range(n_tr):
        nuis = rng.standard_normal((w, d_nuis)) * 6.0
        sig = np.repeat(theta_tr[i : i + 1], w, axis=0) + rng.standard_normal((w, d_theta)) * 0.05
        traj_u[i] = np.concatenate([sig, nuis], axis=-1) @ Q.T

    X_raw_tr = traj_u[:, :2].reshape(n_tr * 2, -1)
    E_tr = np.repeat(theta_tr, 2, axis=0) @ W_true
    mu_c = E_tr.mean(0)
    gids = np.repeat(np.arange(n_tr), 2)

    lam, W_wh, _ = select_quotient_lambda_cv(traj_u, X_raw_tr, E_tr, mu_c, 1.0, gids, lambdas=(1e-3, 1e-2, 1e-1, 1.0, 10.0))
    assert lam <= 1.0
    br_raw = fit_ridge_bridge(X_raw_tr, E_tr, mu_c, 1.0, gamma=1.0)
    br_q = fit_ridge_bridge(X_raw_tr @ W_wh, E_tr, mu_c, 1.0, gamma=1.0)

    # Evaluate on held-out windows with high within-trajectory nuisance
    n_te = 40
    theta_te = rng.uniform(-2.0, 2.0, (n_te, d_theta))
    nuis_te = rng.standard_normal((n_te, d_nuis)) * 6.0
    X_te = np.concatenate([theta_te, nuis_te], axis=-1) @ Q.T
    e_raw = predict_ridge_bridge(br_raw, X_te)
    e_q = predict_ridge_bridge(br_q, X_te @ W_wh)
    e_true = theta_te @ W_true
    cos = lambda a, b: float(
        np.mean(
            np.sum(
                (a - mu_c)
                / np.linalg.norm(a - mu_c, axis=-1, keepdims=True)
                * ((b - mu_c) / np.linalg.norm(b - mu_c, axis=-1, keepdims=True)),
                axis=-1,
            )
        )
    )
    assert cos(e_q, e_true) > cos(e_raw, e_true) + 0.15


def test_orthogonal_subspace_clamping_identity_and_pipeline(tmp_path: Path) -> None:
    torch.manual_seed(0)
    rng = np.random.default_rng(19)
    E_tr = rng.standard_normal((40, 12))
    S_tr = E_tr @ rng.standard_normal((12, 32)) * 0.5 + rng.standard_normal((40, 32)) * 0.1
    sub = fit_parameter_subspace(E_tr, S_tr, rank=8, group_ids=np.repeat(np.arange(20), 2))
    P = torch.from_numpy(sub["P_theta"])
    assert torch.allclose(P @ P, P, atol=1e-4)
    assert torch.allclose(P, P.T, atol=1e-5)

    # Clamping in Walrus block shape [T=4, B=2, C=32, h=4, w=4, d=1]
    s_ten = torch.randn(4, 2, 32, 4, 4, 1)
    s_h = torch.from_numpy(project_text_to_subspace(sub, E_tr[:2]))  # (2, 32)
    s_cl = clamp_hidden_state(s_ten, P, s_h, channel_dim=2)
    assert s_cl.shape == s_ten.shape
    # Orthogonal complement (I - P) is unchanged identically
    I_minus_P = torch.eye(32) - P
    orth_before = torch.einsum("cd,tbdhwk->tbchwk", I_minus_P, s_ten)
    orth_after = torch.einsum("cd,tbdhwk->tbchwk", I_minus_P, s_cl)
    assert torch.allclose(orth_before, orth_after, atol=1e-5)
    # Parameter subspace projection equals s_h identically at every spatial token
    proj_after = torch.einsum("cd,tbdhwk->tbchwk", P, s_cl)
    assert torch.allclose(proj_after[0, :, :, 2, 1, 0], s_h, atol=1e-5)

    # Spearman monotonicity & OOD AUROC helpers
    dists = np.abs(np.array([[0.0, 0.5, 1.0, 2.0], [1.5, 0.5, 0.0, 1.0]]))
    sp = compute_spearman_monotonicity(dists * 0.8, dists)
    assert abs(sp["mean_rho"] - 1.0) < 1e-9
    auc = compute_ood_auroc_with_ci(np.array([0.1, 0.2, 0.15]), np.array([0.8, 0.9, 0.85]), np.array([0.4, 0.5, 0.6]), np.array([0.5, 0.55, 0.45]))
    assert auc["auroc"] == 1.0 and auc["gain_vs_baseline"] > 0.4

    # Full mock end-to-end pipeline
    d_feat, d_e = 24, 16
    W_emb = rng.standard_normal((2, d_e))
    mu_id = rng.standard_normal(d_e) * 0.1

    def _mk_traj(ds: str, theta: float) -> dict:
        base = np.zeros(d_feat, dtype=np.float32)
        base[:4] = theta
        zw = np.stack([base + rng.normal(0, 0.8, d_feat).astype(np.float32) * np.array([0.05] * 4 + [1.0] * (d_feat - 4), dtype=np.float32) for _ in range(4)])
        dz = rng.normal(0, 0.2, (4, d_feat)).astype(np.float32)
        return {"dataset": ds, "theta": float(theta), "z_wins": zw, "dz_wins": dz}

    id_tr = [_mk_traj("rayleigh_benard", float(6.0 + (i % 5))) for i in range(15)] + [_mk_traj("shear_flow", float(4.0 + 0.5 * (i % 4))) for i in range(15)]
    id_te = [_mk_traj("rayleigh_benard", float(6.0 + (i % 5))) for i in range(8)] + [_mk_traj("shear_flow", float(4.0 + 0.5 * (i % 4))) for i in range(8)]
    ood_t = [_mk_traj("turbulent_radiative_layer_2D", -1.0) for _ in range(8)]
    E_tr_m = np.array([t["theta"] * W_emb[0 if t["dataset"] == "rayleigh_benard" else 1] + mu_id for t in id_tr for _ in range(2)], dtype=np.float64)
    c_params = np.concatenate([np.linspace(6.0, 10.0, 15), np.linspace(4.0, 6.0, 15)])
    c_sys = ["rayleigh_benard"] * 15 + ["shear_flow"] * 15
    c_E = np.array([p * W_emb[0 if s == "rayleigh_benard" else 1] + mu_id for p, s in zip(c_params, c_sys)], dtype=np.float64)
    c_dirs = (c_E - mu_id) / np.linalg.norm(c_E - mu_id, axis=-1, keepdims=True)

    id_roll = []
    for k_i in range(6):
        d_arr = np.array([0.0, 0.5, 1.0, 1.5, 2.0])
        id_roll.append(
            {
                "dataset": "rayleigh_benard",
                "theta_true": 7.0,
                "abs_dist": d_arr.tolist(),
                "contexts": {
                    ck: {
                        "unclamped_l1": {"1": 0.2, "3": 0.3, "5": 0.4},
                        "cand_l1": {hs: (0.1 + 0.2 * d_arr).tolist() for hs in ("1", "3", "5")},
                        "cand_l2": {hs: (0.15 + 0.2 * d_arr).tolist() for hs in ("1", "3", "5")},
                    }
                    for ck in ("ctx4", "ctx1_rep")
                },
            }
        )
    ood_roll = [{"dataset": "turbulent_radiative_layer_2D", "unclamped_l1": 0.4, "min_cand_l1": 1.4} for _ in range(6)]
    mock_bundle = {
        "id_train_trajs": id_tr,
        "id_test_trajs": id_te,
        "ood_trajs": ood_t,
        "E_train": E_tr_m,
        "corpus_mean": mu_id,
        "corpus_dirs": c_dirs,
        "corpus_scale": 1.0,
        "corpus_params": c_params,
        "corpus_systems": c_sys,
        "id_rollout_records": id_roll,
        "id_rollout_indices": list(range(6)),
        "ood_rollout_records": ood_roll,
        "rank_ablation": {},
        "subspaces_meta": {"8": {"rank": 8, "gamma_inv": 1.0, "cv_mse": 0.1}},
    }
    res = run_ap_wm_probe(tmp_path / "apwm_out", cfg=APWMConfig(quotient_lambdas=(1e-2, 1e-1, 1.0)), device=torch.device("cpu"), mock_data=mock_bundle)
    assert res["verdict"] in ("PASS", "KILL")
    for fn in ("ap_wm_results.json", "baseline_parity.json", "test1_quotient.json", "test2_clamping.json", "plots/quotient_param_r2.png", "plots/clamped_rollout_curve.png", "plots/ood_roc.png"):
        assert (tmp_path / "apwm_out" / fn).is_file()


def test_batched_clamping_matches_single_item() -> None:
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    E_tr = rng.standard_normal((20, 12))
    S_tr = rng.standard_normal((20, 32))
    sub = fit_parameter_subspace(E_tr, S_tr, rank=8, group_ids=np.repeat(np.arange(10), 2))
    P = torch.from_numpy(sub["P_theta"])
    s_batch_h = torch.from_numpy(project_text_to_subspace(sub, rng.standard_normal((4, 12))))  # (4, 32)
    s_single = torch.randn(4, 1, 32, 3, 5, 1)
    s_quad = s_single.repeat(1, 4, 1, 1, 1, 1)

    clamped_batched = clamp_hidden_state(s_quad, P, s_batch_h, channel_dim=2)
    for bi in range(4):
        clamped_one = clamp_hidden_state(s_single, P, s_batch_h[bi], channel_dim=2)
        assert torch.allclose(clamped_batched[:, bi], clamped_one[:, 0], atol=1e-6)
