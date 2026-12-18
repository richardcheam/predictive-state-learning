"""Frozen Step-by-Step runner for Choice 2: Fixed AP-WM Probe (Baseline Parity + Test 1 + Test 2)."""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import roc_curve

from ap_wm.methods import (
    bootstrap_paired_r2_diff,
    compute_ood_auroc_with_ci,
    compute_r2,
    compute_spearman_monotonicity,
    fit_direct_param_ridge,
    fit_parameter_subspace,
    fit_ridge_bridge,
    parse_physics_parameter,
    predict_direct_param_ridge,
    predict_ridge_bridge,
    project_text_to_subspace,
    retrieval_parameter_predictions,
    select_quotient_lambda_cv,
)
from ap_wm.walrus_runner import (
    embed_texts_offline,
    extract_spaced_features_and_flow,
    load_offline_platonic_assets,
    load_offline_walrus,
    rollout_walrus,
    rollout_walrus_candidates,
)


@dataclass
class APWMConfig:
    n_train_trajs_per_sys: int = 25
    n_test_trajs_per_sys: int = 10
    n_eval_rollout_id_per_sys: int = 3
    n_eval_rollout_ctx1_per_sys: int = 2
    n_eval_rollout_ood: int = 6
    ablation_trajs_per_sys: int = 2
    max_rollout_batch: int = 5
    max_rank_ablation_elapsed_s: float = 3600.0
    ridge_gamma: float = 1.0
    quotient_lambdas: tuple[float, ...] = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)
    subspace_ranks: tuple[int, ...] = (4, 8, 16)
    primary_rank: int = 8
    horizons: tuple[int, ...] = (1, 3, 5)
    platonic_dir: Path = Path("/opt/platonic_reasoner")
    inputs_dir: Path = Path("/var/lib/psl-apwm/inputs")


def _make_text_description(dataset: str, params: dict[str, Any]) -> tuple[str, float]:
    if dataset == "rayleigh_benard":
        ra = float(params["Rayleigh"])
        pr = float(params.get("Prandtl", 1.0))
        txt = (
            "Two-dimensional Rayleigh-Bénard convection: a horizontally periodic fluid layer heated from below and cooled from above, "
            f"at Rayleigh number {ra:.4g} and Prandtl number {pr:g}."
        )
        return txt, float(np.log10(ra))
    if dataset == "shear_flow":
        re_v = float(params["Reynolds"])
        sc = float(params.get("Schmidt", 1.0))
        txt = f"Incompressible Navier-Stokes shear flow in a doubly periodic box with Reynolds number {re_v:.4g} and Schmidt number {sc:g}."
        return txt, float(np.log10(re_v))
    if dataset == "turbulent_radiative_layer_2D":
        tc = float(params.get("t_cool", 1.0))
        txt = (
            "A two-dimensional turbulent radiative mixing layer: hot dilute gas moving over cold dense gas, "
            f"where turbulent mixing creates intermediate-temperature gas that cools radiatively, with cooling time t_cool = {tc:g}."
        )
        return txt, float(np.log10(tc))
    raise ValueError(f"Unknown dataset: {dataset}")


def _candidate_grid(dataset: str) -> list[tuple[str, float]]:
    if dataset == "rayleigh_benard":
        logs = [6.0, 7.0, 7.5, 8.5, 10.0]
        return [(_make_text_description("rayleigh_benard", {"Rayleigh": 10.0**lv, "Prandtl": 1.0})[0], lv) for lv in logs]
    if dataset == "shear_flow":
        logs = [4.0, 4.35, 4.7, 5.2, 5.7]
        return [(_make_text_description("shear_flow", {"Reynolds": 10.0**lv, "Schmidt": 1.0})[0], lv) for lv in logs]
    raise ValueError(dataset)


def _quantile_select(items: list[dict[str, Any]], k: int) -> tuple[list[dict[str, Any]], list[int]]:
    if k >= len(items):
        return list(items), list(range(len(items)))
    order = sorted(range(len(items)), key=lambda idx: (items[idx]["theta"], str(items[idx].get("source_file", idx))))
    pick_pos = [int(round(x)) for x in np.linspace(0, len(order) - 1, k)]
    idxs = [order[p] for p in pick_pos]
    return [items[i] for i in idxs], idxs


def _cosine_ood_scores(pred_e: np.ndarray, corpus_mean: np.ndarray, corpus_dirs: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(pred_e - corpus_mean, axis=-1, keepdims=True)
    dirs = (pred_e - corpus_mean) / np.maximum(norm, 1e-12)
    max_cos = np.max(dirs @ corpus_dirs.T, axis=-1)
    return 1.0 - max_cos


def _save_plots(
    out_dir: Path,
    res_baseline: dict[str, Any],
    res_test1: dict[str, Any],
    res_test2: dict[str, Any],
) -> None:
    plots_dir = out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    # 1. Quotient Parameter R^2 Comparison
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2), dpi=160)
    cats = ["RB log10(Ra)", "SF log10(Re)", "Combined Mean"]
    raw_v = [res_baseline["raw_bridge_top5_r2"]["rb"], res_baseline["raw_bridge_top5_r2"]["sf"], res_baseline["raw_bridge_top5_r2"]["mean"]]
    q_v = [res_test1["quot_bridge_top5_r2"]["rb"], res_test1["quot_bridge_top5_r2"]["sf"], res_test1["quot_bridge_top5_r2"]["mean"]]
    sup_v = [res_baseline["direct_sup_r2"]["rb"], res_baseline["direct_sup_r2"]["sf"], res_baseline["direct_sup_r2"]["mean"]]
    x = np.arange(len(cats))
    w = 0.25
    axes[0].bar(x - w, [100 * v for v in raw_v], width=w, label="Raw Platonic Ridge", color="#6c7a89")
    axes[0].bar(x, [100 * v for v in q_v], width=w, label="Test 1 Quotient Ridge", color="#2a7b88")
    axes[0].bar(x + w, [100 * v for v in sup_v], width=w, label="Direct 100-shot Supervised", color="#d98842")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(cats, fontsize=8)
    axes[0].set_ylabel("Held-Out Parameter R² (%)")
    axes[0].set_title(f"Top-5 Corpus Retrieval R² (Quot - Raw = {100*res_test1['gate1_gain_pp']:+.1f} pp)")
    axes[0].legend(fontsize=8)

    # Right panel: linear readout e_hat -> theta R^2
    raw_e = [res_baseline["raw_e_readout_r2"]["rb"], res_baseline["raw_e_readout_r2"]["sf"], res_baseline["raw_e_readout_r2"]["mean"]]
    q_e = [res_test1["quot_e_readout_r2"]["rb"], res_test1["quot_e_readout_r2"]["sf"], res_test1["quot_e_readout_r2"]["mean"]]
    axes[1].bar(x - 0.17, [100 * v for v in raw_e], width=0.34, label="Raw Bridge -> Linear theta", color="#6c7a89")
    axes[1].bar(x + 0.17, [100 * v for v in q_e], width=0.34, label="Quotient Bridge -> Linear theta", color="#2a7b88")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(cats, fontsize=8)
    axes[1].set_ylabel("Linear Readout R² (%)")
    axes[1].set_title("Embedding Linear Readout R²")
    axes[1].legend(fontsize=8)
    fig.suptitle("AP-WM Probe Test 1: Within-Trajectory Quotient Parameter Recovery", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(plots_dir / "quotient_param_r2.png")
    plt.close(fig)

    # 2. Clamped Rollout Monotonicity Curve (H=5 primary rank)
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.2), dpi=160)
    for ax, ctx_key, title in zip(
        axes,
        ("ctx4", "ctx1_rep"),
        ("4-Frame Context (H=5)", "1-Frame Repeated Context (H=5)"),
    ):
        curve = res_test2["curve_binned"][ctx_key]
        dists = curve["mean_abs_dist"]
        l1s = curve["mean_l1"]
        ses = curve["se_l1"]
        ax.errorbar(dists, l1s, yerr=ses, marker="o", capsize=4, color="#2a7b88", linewidth=1.8, label="Subspace-Clamped (r=8)")
        ax.axhline(curve["unclamped_l1"], color="#6c7a89", linestyle="--", linewidth=1.2, label="Unclamped Walrus")
        rho = res_test2["spearman"][ctx_key]["5"]["mean_rho"]
        ax.set_xlabel("|log10(theta_cand) - log10(theta_true)|")
        ax.set_ylabel("Normalized 5-Step L1 Error")
        ax.set_title(f"{title} · Spearman rho = {rho:+.3f}")
        ax.legend(fontsize=8)
    fig.suptitle("AP-WM Probe Test 2: Orthogonal Subspace Clamping Error vs. Parameter Distance", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(plots_dir / "clamped_rollout_curve.png")
    plt.close(fig)

    # 3. OOD Detection ROC
    fig, ax = plt.subplots(figsize=(5.8, 4.6), dpi=160)
    for key, label, col in (
        ("raw_cos", f"Raw Platonic Cos Dist (AUC={res_test2['ood']['raw_cos']['auroc']:.3f})", "#6c7a89"),
        ("quot_cos", f"Quotient Cos Dist (AUC={res_test1['ood_cos']['auroc']:.3f})", "#3b6998"),
        ("clamped_ratio", f"Clamped Residual Ratio E(h*)/E_unclamped (AUC={res_test2['ood']['clamped_ratio']['auroc']:.3f})", "#2a7b88"),
        ("clamped_min", f"Clamped Min Err min_j E(h_j) (AUC={res_test2['ood']['clamped_min']['auroc']:.3f})", "#2e8b57"),
    ):
        pts = res_test2["roc_curves"][key]
        ax.plot(pts["fpr"], pts["tpr"], label=label, color=col, linewidth=1.8)
    ax.plot([0, 1], [0, 1], "k--", linewidth=0.9, alpha=0.6)
    ax.set_xlabel("False Positive Rate (ID held-out)")
    ax.set_ylabel("True Positive Rate (OOD: Turbulent Radiative Layer 2D)")
    ax.set_title("AP-WM Probe Gate 3: Held-Out OOD System Detection ROC")
    ax.legend(fontsize=7.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(plots_dir / "ood_roc.png")
    plt.close(fig)


def run_ap_wm_probe(
    out_dir: Path,
    *,
    cfg: APWMConfig | None = None,
    device: torch.device | None = None,
    mock_data: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute complete frozen Baseline Parity, Test 1 (Quotient), and Test 2 (Orthogonal Clamping)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = cfg or APWMConfig()
    t0 = time.time()
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if mock_data is not None:
        return _run_from_preextracted(out_dir, mock_data, cfg=cfg, t0=t0)

    import h5py

    platonic = load_offline_platonic_assets(cfg.platonic_dir, device=device)
    walrus = load_offline_walrus(cfg.inputs_dir, device=device)

    # Filter ID corpus strictly (exclude turbulent_radiative_layer_2D from OOD fit & corpus)
    all_texts = platonic["corpus_texts"]
    parsed = [parse_physics_parameter(t) for t in all_texts]
    id_mask = [i for i, (fam, val) in enumerate(parsed) if fam in ("rayleigh_benard", "shear_flow") and np.isfinite(val)]
    id_texts = [all_texts[i] for i in id_mask]
    id_systems = [parsed[i][0] for i in id_mask]
    id_params = np.array([parsed[i][1] for i in id_mask], dtype=np.float64)
    E_id_corpus = embed_texts_offline(platonic, id_texts)
    mu_id = E_id_corpus.mean(axis=0)
    centered_c = E_id_corpus - mu_id
    norms_c = np.linalg.norm(centered_c, axis=-1, keepdims=True)
    dirs_id = centered_c / np.maximum(norms_c, 1e-12)
    scale_id = float(np.median(norms_c))
    print(f"Loaded ID corpus ({len(id_texts)} descriptions, scale={scale_id:.4f}) in {time.time() - t0:.1f}s", flush=True)

    # Pre-select exact 35 RB + 35 SF + 9 TRL = 79 records cleanly before running Walrus
    clips_path = cfg.inputs_dir / "well_test_clips.h5"
    traj_entries: list[dict[str, Any]] = []
    with h5py.File(clips_path, "r") as h5f:
        all_recs = json.loads(h5f.attrs["records_json"])
        for r in all_recs:
            ds_r = str(r["dataset"])
            if ds_r == "rayleigh_benard":
                r["_theta"] = float(np.log10(float(r["params"]["Rayleigh"])))
            elif ds_r == "shear_flow":
                r["_theta"] = float(np.log10(float(r["params"]["Reynolds"])))
            else:
                r["_theta"] = float(np.log10(float(r["params"]["t_cool"])))

        def _preselect_id(ds_name: str) -> list[dict[str, Any]]:
            fam = [r for r in all_recs if r["dataset"] == ds_name]
            t0_list = [r for r in fam if int(r["traj_idx"]) == 0]
            t1_list = sorted([r for r in fam if int(r["traj_idx"]) != 0], key=lambda x: (x["_theta"], str(x["source_file"])))
            n_need_total = cfg.n_train_trajs_per_sys + cfg.n_test_trajs_per_sys
            n_t1 = max(0, min(len(t1_list), n_need_total - len(t0_list)))
            if n_t1 == 0:
                return t0_list[:n_need_total]
            pick = [t1_list[int(round(p))] for p in np.linspace(0, len(t1_list) - 1, n_t1)]
            return t0_list + pick

        recs = _preselect_id("rayleigh_benard") + _preselect_id("shear_flow") + [r for r in all_recs if r["dataset"] == "turbulent_radiative_layer_2D"]
        print(f"Pre-selected {len(recs)}/{len(all_recs)} trajectories for 3-pass spaced extraction", flush=True)

        for idx_rec, r in enumerate(recs):
            g = h5f[r["group"]]
            fields = json.loads(g.attrs["fields_json"])
            bcs = json.loads(g.attrs["bcs_json"])
            params = json.loads(g.attrs["params_json"])
            ds = str(g.attrs["dataset"])
            txt, theta = _make_text_description(ds, params)
            windows = np.asarray(g["windows"], dtype=np.float32)  # (4, 4, H, W, C)
            t_tr0 = time.time()
            z_wins, dz_wins = extract_spaced_features_and_flow(walrus, windows, fields, bcs)
            if idx_rec <= 1:
                vram_gb = float(torch.cuda.max_memory_allocated(device) / 1e9) if device.type == "cuda" else 0.0
                print(
                    f"Traj {idx_rec} ({ds} {windows.shape[2]}x{windows.shape[3]}) 3-pass BF16={time.time() - t_tr0:.2f}s peak_vram={vram_gb:.2f}GB",
                    flush=True,
                )
            traj_entries.append(
                {
                    "group": r["group"],
                    "dataset": ds,
                    "source_file": str(g.attrs["source_file"]),
                    "traj_idx": int(g.attrs["traj_idx"]),
                    "fields": fields,
                    "bcs": bcs,
                    "params": params,
                    "text": txt,
                    "theta": theta,
                    "z_wins": z_wins,  # (2, 1408)
                    "dz_wins": dz_wins,  # (2, 1408)
                }
            )
            if (idx_rec + 1) % 10 == 0 or (idx_rec + 1) == len(recs):
                print(f"Extracted features for {idx_rec + 1}/{len(recs)} trajectories ({time.time() - t0:.1f}s)", flush=True)

    np.savez_compressed(
        out_dir / "features_cache.npz",
        z_wins=np.stack([t["z_wins"] for t in traj_entries], axis=0),
        dz_wins=np.stack([t["dz_wins"] for t in traj_entries], axis=0),
        theta=np.array([t["theta"] for t in traj_entries], dtype=np.float64),
        dataset=np.array([t["dataset"] for t in traj_entries]),
    )

    # Deterministic whole-trajectory split: RB (25 train / 10 test), SF (25 train / 10 test), TRL (9 OOD)
    rb_all = [t for t in traj_entries if t["dataset"] == "rayleigh_benard"]
    sf_all = [t for t in traj_entries if t["dataset"] == "shear_flow"]
    trl_all = [t for t in traj_entries if t["dataset"] == "turbulent_radiative_layer_2D"]
    assert len(rb_all) >= cfg.n_train_trajs_per_sys + 5 and len(sf_all) >= cfg.n_train_trajs_per_sys + 5

    # Stratified permutation per family: take traj_idx==0 first (all 20 parameter files represented in train!)
    rng = np.random.default_rng(0)
    def _split_family(items: list[dict[str, Any]], n_tr: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        t0_items = [x for x in items if x["traj_idx"] == 0]
        rest = [x for x in items if x["traj_idx"] != 0]
        rng.shuffle(rest)
        ordered = t0_items + rest
        return ordered[:n_tr], ordered[n_tr:]

    rb_tr, rb_te = _split_family(rb_all, cfg.n_train_trajs_per_sys)
    sf_tr, sf_te = _split_family(sf_all, cfg.n_train_trajs_per_sys)
    id_train_trajs = rb_tr + sf_tr
    id_test_trajs = rb_te + sf_te

    # Embed texts for train pairs (2 windows per train traj = 100 pairs) + candidate grids
    pair_texts = [t["text"] for t in id_train_trajs for _ in range(2)]
    E_train = embed_texts_offline(platonic, pair_texts)

    cand_grids = {ds: _candidate_grid(ds) for ds in ("rayleigh_benard", "shear_flow")}
    E_cands = {ds: embed_texts_offline(platonic, [x[0] for x in cand_grids[ds]]) for ds in cand_grids}

    # Quantile-stratified selection for Test 2 rollouts across held-out ID + OOD trajectories
    rb_roll, rb_ridx = _quantile_select(rb_te, min(cfg.n_eval_rollout_id_per_sys, len(rb_te)))
    sf_roll, sf_ridx = _quantile_select(sf_te, min(cfg.n_eval_rollout_id_per_sys, len(sf_te)))
    roll_id_sel = rb_roll + sf_roll
    roll_id_indices = rb_ridx + [len(rb_te) + k for k in sf_ridx]

    rb_ctx1, _ = _quantile_select(rb_roll, min(cfg.n_eval_rollout_ctx1_per_sys, len(rb_roll)))
    sf_ctx1, _ = _quantile_select(sf_roll, min(cfg.n_eval_rollout_ctx1_per_sys, len(sf_roll)))
    ctx1_groups = {t["group"] for t in (rb_ctx1 + sf_ctx1)}

    roll_ood_sel, ood_roll_indices = _quantile_select(trl_all, min(cfg.n_eval_rollout_ood, len(trl_all)))

    # Pre-fit subspaces W_inv for ranks r in {4, 8, 16} strictly on the 100 train pairs
    Z_raw_pairs = np.concatenate([t["z_wins"][:2] for t in id_train_trajs], axis=0)
    pair_gids = np.repeat(np.arange(len(id_train_trajs)), 2)
    subspaces = {
        r_val: fit_parameter_subspace(E_train, Z_raw_pairs, rank=r_val, group_ids=pair_gids)
        for r_val in cfg.subspace_ranks
    }
    print(f"Fitted W_inv subspaces for ranks {cfg.subspace_ranks} in {time.time() - t0:.1f}s", flush=True)

    # Evaluate Orthogonal Subspace-Clamped Rollouts (primary rank=8 across quantile-selected ID + OOD trajs)
    sub_p = subspaces[cfg.primary_rank]
    P_t = torch.from_numpy(sub_p["P_theta"]).to(device)
    s_cands_by_ds = {ds: torch.from_numpy(project_text_to_subspace(sub_p, E_cands[ds])).to(device) for ds in cand_grids}

    id_rollout_records = []
    ood_rollout_records = []
    rank_ablation: dict[str, Any] = {}
    with h5py.File(clips_path, "r") as h5f:
        for idx_t, tr in enumerate(roll_id_sel):
            ds = tr["dataset"]
            grid = cand_grids[ds]
            thetas_cand = np.array([g[1] for g in grid], dtype=np.float64)
            abs_dist = np.abs(thetas_cand - tr["theta"])
            roll = np.asarray(h5f[tr["group"]]["rollout"], dtype=np.float32)
            u_ctx4 = roll[:4]
            u_ctx1 = np.repeat(roll[3:4], 4, axis=0)
            u_fut = roll[4:9]
            rms_ref = np.sqrt(np.mean(np.square(u_ctx4), axis=(0, 1, 2)))

            ctxs_to_run: list[tuple[str, np.ndarray]] = [("ctx4", u_ctx4)]
            if tr["group"] in ctx1_groups:
                ctxs_to_run.append(("ctx1_rep", u_ctx1))

            rec_out: dict[str, Any] = {"dataset": ds, "theta_true": tr["theta"], "thetas_cand": thetas_cand.tolist(), "abs_dist": abs_dist.tolist(), "contexts": {}}
            for ctx_name, u_ctx in ctxs_to_run:
                uncl = rollout_walrus(walrus, u_ctx, u_fut, tr["fields"], tr["bcs"], horizons=cfg.horizons, field_rms=rms_ref)
                cl_list = rollout_walrus_candidates(
                    walrus,
                    u_ctx,
                    u_fut,
                    tr["fields"],
                    tr["bcs"],
                    P_theta=P_t,
                    s_theta_cands=s_cands_by_ds[ds],
                    horizons=cfg.horizons,
                    field_rms=rms_ref,
                    max_batch=cfg.max_rollout_batch,
                )
                cand_l1 = {str(h): [c["l1_by_h"][str(h)] for c in cl_list] for h in cfg.horizons}
                cand_l2 = {str(h): [c["l2_by_h"][str(h)] for c in cl_list] for h in cfg.horizons}
                rec_out["contexts"][ctx_name] = {"unclamped_l1": uncl["l1_by_h"], "cand_l1": cand_l1, "cand_l2": cand_l2}
            id_rollout_records.append(rec_out)
            if (idx_t + 1) % 2 == 0 or (idx_t + 1) == len(roll_id_sel):
                print(f"Clamped ID rollout {idx_t + 1}/{len(roll_id_sel)} done ({time.time() - t0:.1f}s)", flush=True)

        # OOD rollouts scored under 4 representative ID candidate hypotheses [RB 6.0, RB 10.0, SF 4.0, SF 5.7]
        ood_id_cands = torch.cat(
            [
                s_cands_by_ds["rayleigh_benard"][[0, -1]],
                s_cands_by_ds["shear_flow"][[0, -1]],
            ],
            dim=0,
        )
        for idx_o, tr in enumerate(roll_ood_sel):
            roll = np.asarray(h5f[tr["group"]]["rollout"], dtype=np.float32)
            u_ctx4, u_fut = roll[:4], roll[4:9]
            rms_ref = np.sqrt(np.mean(np.square(u_ctx4), axis=(0, 1, 2)))
            uncl = rollout_walrus(walrus, u_ctx4, u_fut, tr["fields"], tr["bcs"], horizons=cfg.horizons, field_rms=rms_ref)
            cl_list = rollout_walrus_candidates(
                walrus,
                u_ctx4,
                u_fut,
                tr["fields"],
                tr["bcs"],
                P_theta=P_t,
                s_theta_cands=ood_id_cands,
                horizons=cfg.horizons,
                field_rms=rms_ref,
                max_batch=cfg.max_rollout_batch,
            )
            cand_h5 = [c["l1_by_h"]["5"] for c in cl_list]
            ood_rollout_records.append({"dataset": tr["dataset"], "unclamped_l1": uncl["l1_by_h"]["5"], "min_cand_l1": float(min(cand_h5)), "all_cand_l1": cand_h5})
            if (idx_o + 1) % 2 == 0 or (idx_o + 1) == len(roll_ood_sel):
                print(f"Completed OOD clamped rollout {idx_o + 1}/{len(roll_ood_sel)} ({time.time() - t0:.1f}s)", flush=True)

        # Secondary rank ablation r in {4, 16} at H=1 if remaining elapsed comfortably inside hard cap
        n_ab = cfg.ablation_trajs_per_sys
        ab_sel = rb_roll[:n_ab] + sf_roll[:n_ab]
        if (time.time() - t0) < cfg.max_rank_ablation_elapsed_s:
            for r_alt in [r for r in cfg.subspace_ranks if r != cfg.primary_rank]:
                sub_alt = subspaces[r_alt]
                P_alt = torch.from_numpy(sub_alt["P_theta"]).to(device)
                s_alt_ds = {ds: torch.from_numpy(project_text_to_subspace(sub_alt, E_cands[ds])).to(device) for ds in cand_grids}
                errs_alt, dists_alt = [], []
                for tr in ab_sel:
                    ds = tr["dataset"]
                    grid = cand_grids[ds]
                    dists_alt.append(np.abs(np.array([g[1] for g in grid]) - tr["theta"]))
                    roll = np.asarray(h5f[tr["group"]]["rollout"], dtype=np.float32)
                    rms_ref = np.sqrt(np.mean(np.square(roll[:4]), axis=(0, 1, 2)))
                    cl_list = rollout_walrus_candidates(
                        walrus,
                        roll[:4],
                        roll[4:9],
                        tr["fields"],
                        tr["bcs"],
                        P_theta=P_alt,
                        s_theta_cands=s_alt_ds[ds],
                        horizons=(1,),
                        field_rms=rms_ref,
                        max_batch=cfg.max_rollout_batch,
                    )
                    errs_alt.append([c["l1_by_h"]["1"] for c in cl_list])
                rank_ablation[f"r={r_alt}"] = compute_spearman_monotonicity(np.array(errs_alt), np.array(dists_alt))
                print(f"Completed rank ablation H=1 r={r_alt} ({time.time() - t0:.1f}s)", flush=True)
        else:
            print(f"Skipping secondary rank ablation (elapsed={time.time() - t0:.1f}s >= {cfg.max_rank_ablation_elapsed_s}s)", flush=True)

    bundle = {
        "id_train_trajs": id_train_trajs,
        "id_test_trajs": id_test_trajs,
        "ood_trajs": trl_all,
        "E_train": E_train,
        "E_id_corpus": E_id_corpus,
        "corpus_mean": mu_id,
        "corpus_dirs": dirs_id,
        "corpus_scale": scale_id,
        "corpus_params": id_params,
        "corpus_systems": id_systems,
        "id_rollout_records": id_rollout_records,
        "id_rollout_indices": roll_id_indices,
        "ood_rollout_indices": ood_roll_indices,
        "ood_rollout_records": ood_rollout_records,
        "rank_ablation": rank_ablation,
        "subspaces_meta": {str(k): {"rank": int(v["rank"]), "gamma_inv": float(v["gamma_inv"]), "cv_mse": float(v["cv_mse"])} for k, v in subspaces.items()},
    }
    return _run_from_preextracted(out_dir, bundle, cfg=cfg, t0=t0)


def _run_from_preextracted(
    out_dir: Path,
    bundle: dict[str, Any],
    *,
    cfg: APWMConfig,
    t0: float,
) -> dict[str, Any]:
    id_train_trajs = bundle["id_train_trajs"]
    id_test_trajs = bundle["id_test_trajs"]
    ood_trajs = bundle["ood_trajs"]
    E_train = bundle["E_train"]
    mu_id = bundle["corpus_mean"]
    dirs_id = bundle["corpus_dirs"]
    scale_id = float(bundle["corpus_scale"])
    c_params = bundle["corpus_params"]
    c_systems = bundle["corpus_systems"]

    # Build train pair arrays (2 windows per train trajectory = 100 pairs)
    Z_raw_tr = np.concatenate([t["z_wins"][:2] for t in id_train_trajs], axis=0)
    DZ_tr = np.concatenate([t["dz_wins"][:2] for t in id_train_trajs], axis=0)
    X_cat_tr = np.concatenate([Z_raw_tr, DZ_tr], axis=-1)
    y_tr = np.array([t["theta"] for t in id_train_trajs for _ in range(2)], dtype=np.float64)
    sys_tr = [t["dataset"] for t in id_train_trajs for _ in range(2)]
    tr_gids = np.repeat(np.arange(len(id_train_trajs)), 2)

    # Full unlabeled 4-window trajectory features for Test 1 within-trajectory covariance Sigma_within
    traj_cat_tr = np.stack([np.concatenate([t["z_wins"], t["dz_wins"]], axis=-1) for t in id_train_trajs], axis=0)

    # Held-out test trajectory representations (trajectory mean z_bar & flow delta_z_bar over 4 windows + window 0 for single-window check)
    Z_raw_te = np.stack([t["z_wins"].mean(axis=0) for t in id_test_trajs], axis=0)
    X_cat_te = np.stack([np.concatenate([t["z_wins"].mean(axis=0), t["dz_wins"].mean(axis=0)], axis=-1) for t in id_test_trajs], axis=0)
    y_te = np.array([t["theta"] for t in id_test_trajs], dtype=np.float64)
    sys_te = np.array([t["dataset"] for t in id_test_trajs])

    Z_raw_ood = np.stack([t["z_wins"].mean(axis=0) for t in ood_trajs], axis=0)
    X_cat_ood = np.stack([np.concatenate([t["z_wins"].mean(axis=0), t["dz_wins"].mean(axis=0)], axis=-1) for t in ood_trajs], axis=0)

    # --- Baseline Parity Check ---
    raw_bridge = fit_ridge_bridge(Z_raw_tr, E_train, mu_id, scale_id, gamma=cfg.ridge_gamma)
    e_hat_raw_te = predict_ridge_bridge(raw_bridge, Z_raw_te)
    e_hat_raw_ood = predict_ridge_bridge(raw_bridge, Z_raw_ood)
    e_hat_raw_tr = predict_ridge_bridge(raw_bridge, Z_raw_tr)

    raw_top1, raw_top5 = retrieval_parameter_predictions(e_hat_raw_te, dirs_id, mu_id, c_params, c_systems, sys_te.tolist())
    # Linear readout e_hat -> log10(theta) fitted strictly per family on the 100 train pairs
    rb_mask_tr, sf_mask_tr = np.array([s == "rayleigh_benard" for s in sys_tr]), np.array([s == "shear_flow" for s in sys_tr])
    rb_mask_te, sf_mask_te = (sys_te == "rayleigh_benard"), (sys_te == "shear_flow")

    def _per_family_readout_eval(e_tr_arr: np.ndarray, e_te_arr: np.ndarray) -> np.ndarray:
        out = np.zeros(len(e_te_arr), dtype=np.float64)
        for m_tr, m_te, gid_m in ((rb_mask_tr, rb_mask_te, tr_gids[rb_mask_tr]), (sf_mask_tr, sf_mask_te, tr_gids[sf_mask_tr])):
            mdl = fit_direct_param_ridge(e_tr_arr[m_tr], y_tr[m_tr], group_ids=gid_m)
            out[m_te] = predict_direct_param_ridge(mdl, e_te_arr[m_te])
        return out

    raw_lin_pred = _per_family_readout_eval(e_hat_raw_tr, e_hat_raw_te)

    # Strong 100-shot Direct Supervised Comparator (bypassing text JEPA)
    sup_pred = np.zeros(len(y_te), dtype=np.float64)
    for m_tr, m_te, gid_m in ((rb_mask_tr, rb_mask_te, tr_gids[rb_mask_tr]), (sf_mask_tr, sf_mask_te, tr_gids[sf_mask_tr])):
        mdl = fit_direct_param_ridge(Z_raw_tr[m_tr], y_tr[m_tr], group_ids=gid_m)
        sup_pred[m_te] = predict_direct_param_ridge(mdl, Z_raw_te[m_te])

    def _family_r2_dict(pred_arr: np.ndarray) -> dict[str, float]:
        r2_rb = compute_r2(y_te[rb_mask_te], pred_arr[rb_mask_te])
        r2_sf = compute_r2(y_te[sf_mask_te], pred_arr[sf_mask_te])
        return {"rb": r2_rb, "sf": r2_sf, "mean": float(0.5 * (r2_rb + r2_sf))}

    raw_cos_id = _cosine_ood_scores(e_hat_raw_te, mu_id, dirs_id)
    raw_cos_ood = _cosine_ood_scores(e_hat_raw_ood, mu_id, dirs_id)
    res_baseline = {
        "raw_bridge_top1_r2": _family_r2_dict(raw_top1),
        "raw_bridge_top5_r2": _family_r2_dict(raw_top5),
        "raw_e_readout_r2": _family_r2_dict(raw_lin_pred),
        "direct_sup_r2": _family_r2_dict(sup_pred),
        "ood_cos": compute_ood_auroc_with_ci(raw_cos_id, raw_cos_ood),
    }

    # --- Test 1: Within-Trajectory Quotient Alignment ---
    best_lam, W_quot, cv_scores = select_quotient_lambda_cv(
        traj_cat_tr,
        X_cat_tr,
        E_train,
        mu_id,
        scale_id,
        tr_gids,
        lambdas=cfg.quotient_lambdas,
        gamma=cfg.ridge_gamma,
    )
    X_q_tr = X_cat_tr @ W_quot
    X_q_te = X_cat_te @ W_quot
    X_q_ood = X_cat_ood @ W_quot

    quot_bridge = fit_ridge_bridge(X_q_tr, E_train, mu_id, scale_id, gamma=cfg.ridge_gamma)
    e_hat_q_te = predict_ridge_bridge(quot_bridge, X_q_te)
    e_hat_q_ood = predict_ridge_bridge(quot_bridge, X_q_ood)
    e_hat_q_tr = predict_ridge_bridge(quot_bridge, X_q_tr)

    q_top1, q_top5 = retrieval_parameter_predictions(e_hat_q_te, dirs_id, mu_id, c_params, c_systems, sys_te.tolist())
    q_lin_pred = _per_family_readout_eval(e_hat_q_tr, e_hat_q_te)

    # Paired bootstrap CIs for Gate 1 improvement (standardized within-family z-scored parameters so RB + SF combine cleanly)
    y_norm_te = np.zeros_like(y_te)
    p_raw_norm, p_q_norm = np.zeros_like(y_te), np.zeros_like(y_te)
    for m_te in (rb_mask_te, sf_mask_te):
        mu_f, sd_f = y_te[m_te].mean(), max(y_te[m_te].std(), 1e-8)
        y_norm_te[m_te] = (y_te[m_te] - mu_f) / sd_f
        p_raw_norm[m_te] = (raw_top5[m_te] - mu_f) / sd_f
        p_q_norm[m_te] = (q_top5[m_te] - mu_f) / sd_f
    ci_gate1 = bootstrap_paired_r2_diff(y_norm_te, p_q_norm, p_raw_norm, n_boot=2000, seed=0)

    q_cos_id = _cosine_ood_scores(e_hat_q_te, mu_id, dirs_id)
    q_cos_ood = _cosine_ood_scores(e_hat_q_ood, mu_id, dirs_id)
    top5_q_dict = _family_r2_dict(q_top5)
    gate1_gain = float(top5_q_dict["mean"] - res_baseline["raw_bridge_top5_r2"]["mean"])
    gate1_pass = bool(gate1_gain >= 0.10)

    res_test1 = {
        "best_lambda_cv": best_lam,
        "cv_cos_by_lambda": cv_scores,
        "quot_bridge_top1_r2": _family_r2_dict(q_top1),
        "quot_bridge_top5_r2": top5_q_dict,
        "quot_e_readout_r2": _family_r2_dict(q_lin_pred),
        "gate1_gain_pp": gate1_gain,
        "gate1_ci95_std": ci_gate1,
        "ood_cos": compute_ood_auroc_with_ci(q_cos_id, q_cos_ood, baseline_id=raw_cos_id, baseline_ood=raw_cos_ood),
        "passed": gate1_pass,
    }

    # --- Test 2: Orthogonal Subspace Clamping & Gate 2 / Gate 3 Metrics ---
    id_roll = bundle["id_rollout_records"]
    ood_roll = bundle["ood_rollout_records"]
    spearman_tbl: dict[str, dict[str, Any]] = {"ctx4": {}, "ctx1_rep": {}}
    curve_binned: dict[str, Any] = {}
    for ctx_k in ("ctx4", "ctx1_rep"):
        ctx_roll = [r for r in id_roll if ctx_k in r["contexts"]]
        for h in cfg.horizons:
            hs = str(h)
            e_mat = np.array([r["contexts"][ctx_k]["cand_l1"][hs] for r in ctx_roll], dtype=np.float64)
            d_mat = np.array([r["abs_dist"] for r in ctx_roll], dtype=np.float64)
            spearman_tbl[ctx_k][hs] = compute_spearman_monotonicity(e_mat, d_mat, n_boot=2000, seed=h)

        # Binned error vs |log10(theta) - theta_true| at H=5 for plotting
        e5 = np.array([r["contexts"][ctx_k]["cand_l1"]["5"] for r in ctx_roll], dtype=np.float64)
        d5 = np.array([r["abs_dist"] for r in ctx_roll], dtype=np.float64)
        bins = [0.0, 0.25, 0.75, 1.25, 2.25, 5.0]
        m_d, m_e, se_e = [], [], []
        for b0, b1 in zip(bins[:-1], bins[1:]):
            mask = (d5 >= b0) & (d5 < b1)
            if mask.any():
                vals = e5[mask]
                m_d.append(float(d5[mask].mean()))
                m_e.append(float(vals.mean()))
                se_e.append(float(vals.std(ddof=1) / np.sqrt(max(len(vals), 1))))
        uncl_5 = float(np.mean([r["contexts"][ctx_k]["unclamped_l1"]["5"] for r in ctx_roll]))
        curve_binned[ctx_k] = {"mean_abs_dist": m_d, "mean_l1": m_e, "se_l1": se_e, "unclamped_l1": uncl_5}

    # Gate 2 pass check: primary 4-frame context at H=5 achieves Spearman rho > 0.50 (with full H in {1,3,5} reported)
    gate2_rho = float(spearman_tbl["ctx4"]["5"]["mean_rho"])
    gate2_pass = bool(gate2_rho > 0.50)

    # Gate 3: Verifier-calibrated OOD detection (matched trajectory subset: raw cosine vs clamped residual ratio & min_j E)
    id_ratio = np.array(
        [min(r["contexts"]["ctx4"]["cand_l1"]["5"]) / max(r["contexts"]["ctx4"]["unclamped_l1"]["5"], 1e-8) for r in id_roll],
        dtype=np.float64,
    )
    ood_ratio = np.array([o["min_cand_l1"] / max(o["unclamped_l1"], 1e-8) for o in ood_roll], dtype=np.float64)
    id_min = np.array([min(r["contexts"]["ctx4"]["cand_l1"]["5"]) for r in id_roll], dtype=np.float64)
    ood_min = np.array([o["min_cand_l1"] for o in ood_roll], dtype=np.float64)

    # Raw cosine OOD scores matched identically to the Test 2 rollout trajectory subset
    n_id_r, n_ood_r = len(id_roll), len(ood_roll)
    roll_idx = bundle.get("id_rollout_indices", list(range(n_id_r)))
    ood_idx = bundle.get("ood_rollout_indices", list(range(n_ood_r)))
    raw_cos_id_sub = raw_cos_id[roll_idx]
    q_cos_id_sub = q_cos_id[roll_idx]
    raw_cos_ood_sub = raw_cos_ood[ood_idx]
    q_cos_ood_sub = q_cos_ood[ood_idx]

    ood_ratio_stats = compute_ood_auroc_with_ci(id_ratio, ood_ratio, baseline_id=raw_cos_id_sub, baseline_ood=raw_cos_ood_sub, seed=1)
    ood_min_stats = compute_ood_auroc_with_ci(id_min, ood_min, baseline_id=raw_cos_id_sub, baseline_ood=raw_cos_ood_sub, seed=2)
    raw_cos_sub_stats = compute_ood_auroc_with_ci(raw_cos_id_sub, raw_cos_ood_sub, seed=3)

    y_ood = np.concatenate([np.zeros(n_id_r), np.ones(n_ood_r)])
    roc_curves = {}
    for k_roc, ids_arr, oods_arr in (
        ("raw_cos", raw_cos_id_sub, raw_cos_ood_sub),
        ("quot_cos", q_cos_id_sub, q_cos_ood_sub),
        ("clamped_ratio", id_ratio, ood_ratio),
        ("clamped_min", id_min, ood_min),
    ):
        fpr, tpr, _ = roc_curve(y_ood, np.concatenate([ids_arr, oods_arr]))
        roc_curves[k_roc] = {"fpr": fpr.tolist(), "tpr": tpr.tolist()}

    best_verif = ood_ratio_stats if ood_ratio_stats["auroc"] >= ood_min_stats["auroc"] else ood_min_stats
    # Gate 3: AUROC beats raw cosine by >= +15.0 pp OR achieves >= 0.90 with significant gain (CI_lo > 0)
    gate3_pass = bool(
        (best_verif["gain_vs_baseline"] >= 0.15)
        or (best_verif["auroc"] >= 0.90 and best_verif["gain_ci95_lo"] > 0.0)
    )

    res_test2 = {
        "subspaces_meta": bundle["subspaces_meta"],
        "spearman": spearman_tbl,
        "rank_ablation_h1": bundle["rank_ablation"],
        "curve_binned": curve_binned,
        "ood": {
            "raw_cos": raw_cos_sub_stats,
            "clamped_ratio": ood_ratio_stats,
            "clamped_min": ood_min_stats,
        },
        "roc_curves": roc_curves,
        "gate2_passed": gate2_pass,
        "gate3_passed": gate3_pass,
    }

    overall_pass = bool(gate1_pass and gate2_pass and gate3_pass)
    verdict = "PASS" if overall_pass else "KILL"

    (out_dir / "baseline_parity.json").write_text(json.dumps(res_baseline, indent=2) + "\n")
    (out_dir / "test1_quotient.json").write_text(json.dumps(res_test1, indent=2) + "\n")
    (out_dir / "test2_clamping.json").write_text(json.dumps(res_test2, indent=2) + "\n")
    _save_plots(out_dir, res_baseline, res_test1, res_test2)

    final_res = {
        "verdict": verdict,
        "elapsed_seconds": float(time.time() - t0),
        "gates": {
            "gate1_quotient_param_r2_pass": gate1_pass,
            "gate1_gain_pp": gate1_gain,
            "gate2_clamping_spearman_pass": gate2_pass,
            "gate2_spearman_rho_h5_ctx4": gate2_rho,
            "gate3_ood_abstention_pass": gate3_pass,
            "gate3_best_auroc": float(best_verif["auroc"]),
            "gate3_gain_vs_raw_cos": float(best_verif["gain_vs_baseline"]),
        },
        "baseline_parity": res_baseline,
        "test1_quotient": res_test1,
        "test2_clamping": res_test2,
    }
    (out_dir / "ap_wm_results.json").write_text(json.dumps(final_res, indent=2) + "\n")
    print(f"AP-WM Probe finished in {final_res['elapsed_seconds']:.1f}s. Verdict: {verdict}", flush=True)
    return final_res


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--inputs-dir", type=Path, default=Path("/var/lib/psl-apwm/inputs"))
    p.add_argument("--platonic-dir", type=Path, default=Path("/opt/platonic_reasoner"))
    args = p.parse_args()
    cfg = APWMConfig(inputs_dir=args.inputs_dir, platonic_dir=args.platonic_dir)
    run_ap_wm_probe(args.out_dir, cfg=cfg)


if __name__ == "__main__":
    main()
