"""Frozen empirical probe package (Choice 2: Fixed AP-WM Probe) over Walrus and Platonic Reasoning."""

from ap_wm.methods import (
    clamp_hidden_state,
    compute_ood_auroc_with_ci,
    compute_spearman_monotonicity,
    compute_within_covariance,
    fit_direct_param_ridge,
    fit_parameter_subspace,
    fit_quotient_whitener,
    fit_ridge_bridge,
    parse_physics_parameter,
    predict_ridge_bridge,
    select_quotient_lambda_cv,
)

__all__ = [
    "clamp_hidden_state",
    "compute_ood_auroc_with_ci",
    "compute_spearman_monotonicity",
    "compute_within_covariance",
    "fit_direct_param_ridge",
    "fit_parameter_subspace",
    "fit_quotient_whitener",
    "fit_ridge_bridge",
    "parse_physics_parameter",
    "predict_ridge_bridge",
    "select_quotient_lambda_cv",
]
