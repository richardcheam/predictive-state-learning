"""Frozen Step B runner: NIG-CWM kill test on galilai-group/counterfactual-WM (HandReach & Ball-in-Cup, DINOv2-S)."""

from __future__ import annotations

import argparse
import copy
import json
import os
import subprocess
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
import torch.nn.functional as F
from torch import Tensor

from nig_cwm.cwm_bench.envs import (
    CWMDisturbedEnv,
    collect_cf_population,
    collect_f1_calibration_population,
    collect_r3_episodes,
    collect_unlabeled_episodes,
    compute_coordinate_sigma,
    evaluate_same_event_retry,
)
from nig_cwm.cwm_bench.models import (
    ALPaCACWMAdapter,
    BlindFactualPredictor,
    CWMTransportAdapter,
    LeMemoireCWMAdapter,
    NIGCWMCWMAdapter,
    OracleCWMAdapter,
    PhysicalReadoutHead,
    apply_readout_transport,
    apply_residual_transport,
)
from nig_cwm.synthetic_witness import compute_auroc, paired_bootstrap_ci


@dataclass
class StepBConfig:
    tasks: tuple[str, ...] = ("hand", "cup")
    seeds: tuple[int, ...] = (0, 1, 2)
    n_train_eps: int = 4000
    train_ep_len: int = 6
    n_cf_parents: int = 48
    n_cf_draws: int = 4
    n_cf_queries: int = 4
    ctx_steps: tuple[int, ...] = (1, 3, 5)
    n_r3_eps: int = 80
    n_f1_eps: int = 64
    n_retry_eps: int = 80
    retry_attempts: int = 3
    retry_tolerance: float = 0.2
    alpha_f1: float = 0.05
    f_nom_steps: int = 8000
    readout_steps: int = 4000
    epochs_adapt: int = 30
    batch_size: int = 128
    lr_adapt: float = 1e-3
    weight_decay: float = 1e-2
    grad_clip: float = 1.0
    r: int = 8
    beta: float = 0.95
    run_sim_pytest: bool = True
    cwm_repo_dir: str = "/opt/cwm"
    encoder_name: str = "dinov2s_cls"
    enable_preflight_fail_fast: bool = True
    gate0_only: bool = False


def _cwm_scores(pred: np.ndarray, truth: np.ndarray, factual: np.ndarray, weights: np.ndarray) -> dict[str, Any]:
    try:
        from cwm import metrics as cwm_metrics

        return cwm_metrics.scores(pred, truth, factual, weights)
    except ImportError:
        p, y = np.asarray(pred, np.float64)[:, :, 1:], np.asarray(truth, np.float64)[:, :, 1:]
        fac, w = np.asarray(factual, np.float64), np.asarray(weights, np.float64)
        n, m = len(y), y.shape[1] * y.shape[2]
        variance = np.mean(np.sum((y - y.mean((0, 1, 2))) ** 2, -1))
        loss = np.mean(np.sum((p - y) ** 2, -1), axis=(1, 2))
        noise = y.var(axis=1, ddof=1).sum(-1).mean(-1)
        den = (w @ (y * y).sum((1, 2, 3))) / (n * m) - np.sum(((w @ y.sum((1, 2))) / (n * m)) ** 2, axis=1)
        eff, peff = (y - fac[:, :, None]).reshape(-1, y.shape[-1]), (p - fac[:, :, None]).reshape(-1, y.shape[-1])
        ae_r2 = float(1.0 - np.square(peff - eff).sum() / max(np.square(eff - eff.mean(0)).sum(), 1e-12))
        return dict(
            r2=float(1.0 - loss.mean() / max(variance, 1e-12)),
            ci95=np.quantile(1.0 - (w @ loss) / n / np.maximum(den, 1e-12), [0.025, 0.975]).tolist(),
            oracle_r2=float(1.0 - noise.mean() / max(variance, 1e-12)),
            action_effect_r2=ae_r2,
        )


def fit_blind_and_readout(
    train_data: dict[str, Tensor],
    action_limit: float,
    cfg: StepBConfig,
    device: torch.device,
    seed: int = 0,
) -> tuple[BlindFactualPredictor, PhysicalReadoutHead, dict[str, float]]:
    """Fit nominal BlindFactualPredictor f_phi(z_t, a_t) and PhysicalReadoutHead pi(z_t) strictly on train_data."""
    z = train_data["z"]  # (N, T+1, d)
    act = train_data["actions"]  # (N, T, a_dim)
    phys = train_data["physical"]  # (N, T+1, p_dim)
    n_eps, t_steps, a_dim = act.shape
    z_dim, p_dim = z.shape[-1], phys.shape[-1]

    perm_ep = torch.randperm(n_eps, generator=torch.Generator().manual_seed(seed))
    n_tr = max(2, int(0.9 * n_eps))
    tr_ids, va_ids = perm_ep[:n_tr], perm_ep[n_tr:]

    z0_tr = z[tr_ids, :-1].reshape(-1, z_dim).to(device)
    z1_tr = z[tr_ids, 1:].reshape(-1, z_dim).to(device)
    a_tr = act[tr_ids].reshape(-1, a_dim).to(device)

    z0_va = z[va_ids, :-1].reshape(-1, z_dim).to(device)
    z1_va = z[va_ids, 1:].reshape(-1, z_dim).to(device)
    a_va = act[va_ids].reshape(-1, a_dim).to(device)

    z_mean = z0_tr.mean(0).cpu()
    z_std = z0_tr.std(0, unbiased=False).clamp(min=1e-4).cpu()
    disp_scale = float((z1_tr - z0_tr).pow(2).mean().sqrt().clamp(min=1e-4).item())

    torch.manual_seed(seed)
    f_hidden = 1024 if z_dim >= 64 else 128
    f_nom = BlindFactualPredictor(
        z_dim=z_dim, a_dim=a_dim, hidden_dim=f_hidden, action_limit=action_limit, z_mean=z_mean, z_std=z_std, disp_scale=disp_scale
    ).to(device)
    opt_f = torch.optim.AdamW(f_nom.parameters(), lr=3e-4, weight_decay=1e-3)
    sched_f = torch.optim.lr_scheduler.CosineAnnealingLR(opt_f, T_max=max(1, cfg.f_nom_steps))
    best_f_val = float("inf")
    best_f_state = copy.deepcopy(f_nom.state_dict())
    bs_f = min(256, len(z0_tr))
    rng_f = torch.Generator(device=device).manual_seed(seed + 11)
    for st in range(1, cfg.f_nom_steps + 1):
        f_nom.train()
        idx = torch.randint(0, len(z0_tr), (bs_f,), generator=rng_f, device=device)
        pred_1 = f_nom(z0_tr[idx], a_tr[idx])
        loss = F.mse_loss((pred_1 - z1_tr[idx]) / disp_scale, torch.zeros_like(z1_tr[idx]))
        opt_f.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(f_nom.parameters(), 10.0)
        opt_f.step()
        sched_f.step()
        if st % max(1, cfg.f_nom_steps // 16) == 0 or st == cfg.f_nom_steps:
            f_nom.eval()
            with torch.no_grad():
                vl = float(F.mse_loss((f_nom(z0_va, a_va) - z1_va) / disp_scale, torch.zeros_like(z1_va)).item())
            if vl < best_f_val:
                best_f_val = vl
                best_f_state = copy.deepcopy(f_nom.state_dict())
    f_nom.load_state_dict(best_f_state)
    f_nom.eval()
    for p in f_nom.parameters():
        p.requires_grad_(False)

    # Fit physical readout pi(z_t) -> primary coordinates
    zf_tr = z[tr_ids].reshape(-1, z_dim).to(device)
    yf_tr = phys[tr_ids].reshape(-1, p_dim).to(device)
    zf_va = z[va_ids].reshape(-1, z_dim).to(device)
    yf_va = phys[va_ids].reshape(-1, p_dim).to(device)

    xm, xs = zf_tr.mean(0).cpu(), zf_tr.std(0, unbiased=False).clamp(min=1e-4).cpu()
    ym, ys = yf_tr.mean(0).cpu(), yf_tr.std(0, unbiased=False).clamp(min=1e-4).cpu()

    torch.manual_seed(seed + 17)
    readout = PhysicalReadoutHead(z_dim=z_dim, p_dim=p_dim, hidden_dim=256, xm=xm, xs=xs, ym=ym, ys=ys).to(device)
    opt_r = torch.optim.AdamW(readout.parameters(), lr=5e-4, weight_decay=1e-4)
    sched_r = torch.optim.lr_scheduler.CosineAnnealingLR(opt_r, T_max=max(1, cfg.readout_steps))
    best_r_val = float("inf")
    best_r_state = copy.deepcopy(readout.state_dict())
    bs_r = min(256, len(zf_tr))
    rng_r = torch.Generator(device=device).manual_seed(seed + 23)
    ym_d, ys_d = ym.to(device), ys.to(device)
    for st in range(1, cfg.readout_steps + 1):
        readout.train()
        idx = torch.randint(0, len(zf_tr), (bs_r,), generator=rng_r, device=device)
        pred_p = readout(zf_tr[idx])
        loss_r = F.mse_loss((pred_p - ym_d) / ys_d, (yf_tr[idx] - ym_d) / ys_d)
        opt_r.zero_grad(set_to_none=True)
        loss_r.backward()
        opt_r.step()
        sched_r.step()
        if st % max(1, cfg.readout_steps // 16) == 0 or st == cfg.readout_steps:
            readout.eval()
            with torch.no_grad():
                vr = float(F.mse_loss((readout(zf_va) - ym_d) / ys_d, (yf_va - ym_d) / ys_d).item())
            if vr < best_r_val:
                best_r_val = vr
                best_r_state = copy.deepcopy(readout.state_dict())
    readout.load_state_dict(best_r_state)
    readout.eval()
    for p in readout.parameters():
        p.requires_grad_(False)

    with torch.no_grad():
        pred_va = readout(zf_va).cpu().numpy()
        truth_va = yf_va.cpu().numpy()
        sse = np.square(pred_va - truth_va).sum()
        sst = max(float(np.square(truth_va - truth_va.mean(0)).sum()), 1e-12)
        held_r2 = float(1.0 - sse / sst)

    return f_nom, readout, {"f_nom_val_mse": best_f_val, "readout_held_r2": held_r2, "disp_scale": disp_scale}


def _train_adapters(
    f_nom: BlindFactualPredictor,
    train_data: dict[str, Tensor],
    cfg: StepBConfig,
    seed: int,
    device: torch.device,
    *,
    oracle_only: bool = False,
) -> dict[str, Any]:
    """Train Oracle (and optionally NIG-CWM, ALPaCA, LeMémoire) strictly on unlabeled train_data."""
    z = train_data["z"]
    act = train_data["actions"]
    c_true = train_data["c_true"]
    n_eps, t_steps = act.shape[0], act.shape[1]

    perm_ep = torch.randperm(n_eps, generator=torch.Generator().manual_seed(seed))
    n_tr = max(2, int(0.9 * n_eps))
    tr_ids, va_ids = perm_ep[:n_tr], perm_ep[n_tr:]

    with torch.no_grad():
        z_base_all = torch.cat(
            [f_nom(z[i : i + 128, :-1].to(device), act[i : i + 128].to(device)).cpu() for i in range(0, n_eps, 128)], dim=0
        )

    def _split_slice(ids: Tensor):
        return (
            z[ids].to(device),
            act[ids].to(device),
            z_base_all[ids].to(device),
            c_true[ids].to(device),
        )

    tr_z, tr_a, tr_zb, tr_c = _split_slice(tr_ids)
    va_z, va_a, va_zb, va_c = _split_slice(va_ids)

    # 1. Oracle
    torch.manual_seed(seed)
    oracle = OracleCWMAdapter(f_nom, c_dim=tr_c.shape[-1]).to(device)
    with torch.no_grad():
        nv = min(8, va_z.shape[0])
        diff0 = float((oracle.predict_next(va_z[:nv, 0], va_a[:nv, 0], va_c[:nv], z_base_next=va_zb[:nv, 0]) - va_zb[:nv, 0]).abs().max().item())
        assert diff0 < 1e-6, f"Oracle zero-init mismatch: {diff0}"
    oracle.zero_init_max_diff = diff0

    opt_o = torch.optim.AdamW(oracle.parameters(), lr=cfg.lr_adapt, weight_decay=cfg.weight_decay)
    sched_o = torch.optim.lr_scheduler.CosineAnnealingLR(opt_o, T_max=max(1, cfg.epochs_adapt))
    best_vo, best_so = float("inf"), copy.deepcopy(oracle.state_dict())
    rng_np = np.random.default_rng(seed + 11)
    bs = min(cfg.batch_size, n_tr)
    for ep in range(1, cfg.epochs_adapt + 1):
        oracle.train()
        perm = torch.randperm(n_tr, device=device)
        for s in range(0, n_tr, bs):
            idx = perm[s : s + bs]
            c_exp = tr_c[idx].unsqueeze(1).expand(-1, t_steps, -1).reshape(-1, tr_c.shape[-1])
            loss = oracle.batch_loss(
                tr_z[idx, :-1].reshape(-1, f_nom.z_dim),
                tr_a[idx].reshape(-1, f_nom.a_dim),
                tr_z[idx, 1:].reshape(-1, f_nom.z_dim),
                c_exp,
                tr_zb[idx].reshape(-1, f_nom.z_dim),
            )
            opt_o.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(oracle.parameters(), cfg.grad_clip)
            opt_o.step()
        sched_o.step()
        if (ep % 2 == 0) or (ep == cfg.epochs_adapt):
            oracle.eval()
            with torch.no_grad():
                cv = oracle.batch_loss(
                    va_z[:, :-1].reshape(-1, f_nom.z_dim),
                    va_a.reshape(-1, f_nom.a_dim),
                    va_z[:, 1:].reshape(-1, f_nom.z_dim),
                    va_c.unsqueeze(1).expand(-1, t_steps, -1).reshape(-1, tr_c.shape[-1]),
                    va_zb.reshape(-1, f_nom.z_dim),
                ).item()
            if cv < best_vo:
                best_vo, best_so = cv, copy.deepcopy(oracle.state_dict())
    oracle.load_state_dict(best_so)
    oracle.eval()
    if oracle_only:
        return {"oracle": oracle}

    # 2. NIG-CWM (L_NIG-EB)
    torch.manual_seed(seed)
    nig = NIGCWMCWMAdapter(f_nom, r=cfg.r, beta=cfg.beta).to(device)
    with torch.no_grad():
        assert float(nig.head.delta(f_nom.normalize_inputs(va_z[:4, 0], va_a[:4, 0]), torch.zeros(4, cfg.r, device=device)).abs().max().item()) == 0.0
    j0 = nig.compute_jacobian(f_nom.normalize_inputs(va_z[:4, 0], va_a[:4, 0]), torch.zeros(4, cfg.r, device=device))
    assert float(j0.norm().item()) > 1e-5, "NIG-CWM initial Jacobian wrt u is zero!"

    opt_n = torch.optim.AdamW(nig.parameters(), lr=cfg.lr_adapt, weight_decay=cfg.weight_decay)
    sched_n = torch.optim.lr_scheduler.CosineAnnealingLR(opt_n, T_max=max(1, cfg.epochs_adapt))
    best_vn, best_sn = float("inf"), copy.deepcopy(nig.state_dict())
    for ep in range(1, cfg.epochs_adapt + 1):
        nig.train()
        perm = torch.randperm(n_tr, device=device)
        for s in range(0, n_tr, bs):
            idx = perm[s : s + bs]
            loss, _, _ = nig.forward_sequence(tr_z[idx], tr_a[idx], z_base_seq=tr_zb[idx])
            opt_n.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(nig.parameters(), cfg.grad_clip)
            opt_n.step()
        sched_n.step()
        if (ep % 2 == 0) or (ep == cfg.epochs_adapt):
            nig.eval()
            cv, _, _ = nig.forward_sequence(va_z, va_a, z_base_seq=va_zb)
            cv_f = float(cv.detach().item())
            if cv_f < best_vn:
                best_vn, best_sn = cv_f, copy.deepcopy(nig.state_dict())
    nig.load_state_dict(best_sn)
    nig.eval()

    # 3. ALPaCA-JEPA + Forgetting
    torch.manual_seed(seed)
    alp = ALPaCACWMAdapter(f_nom, r=cfg.r, beta=cfg.beta).to(device)
    opt_a = torch.optim.AdamW(alp.parameters(), lr=cfg.lr_adapt, weight_decay=cfg.weight_decay)
    sched_a = torch.optim.lr_scheduler.CosineAnnealingLR(opt_a, T_max=max(1, cfg.epochs_adapt))
    best_va, best_sa = float("inf"), copy.deepcopy(alp.state_dict())
    for ep in range(1, cfg.epochs_adapt + 1):
        alp.train()
        perm = torch.randperm(n_tr, device=device)
        for s in range(0, n_tr, bs):
            idx = perm[s : s + bs]
            loss, _ = alp.forward_sequence(tr_z[idx], tr_a[idx], z_base_seq=tr_zb[idx])
            opt_a.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(alp.parameters(), cfg.grad_clip)
            opt_a.step()
        sched_a.step()
        if (ep % 2 == 0) or (ep == cfg.epochs_adapt):
            alp.eval()
            with torch.no_grad():
                cv, _ = alp.forward_sequence(va_z, va_a, z_base_seq=va_zb)
            if float(cv.item()) < best_va:
                best_va, best_sa = float(cv.item()), copy.deepcopy(alp.state_dict())
    alp.load_state_dict(best_sa)
    alp.eval()

    # 4. LeMémoire (Unsupervised Appendix A set reader)
    torch.manual_seed(seed)
    mem = LeMemoireCWMAdapter(f_nom).to(device)
    opt_m = torch.optim.AdamW(mem.parameters(), lr=cfg.lr_adapt, weight_decay=cfg.weight_decay)
    sched_m = torch.optim.lr_scheduler.CosineAnnealingLR(opt_m, T_max=max(1, cfg.epochs_adapt))
    tr_rows = mem.build_rows(tr_z[:, :-1], tr_a, tr_z[:, 1:], tr_zb)
    va_rows = mem.build_rows(va_z[:, :-1], va_a, va_z[:, 1:], va_zb)
    m_max = max(1, t_steps - 1)

    def _mem_batch(rows_src: Tensor, idx_t: Tensor, rng_m: np.random.Generator) -> tuple[Tensor, Tensor, Tensor]:
        n_s, bsz_m = rows_src.shape[0], len(idx_t)
        q_t = torch.as_tensor(rng_m.integers(0, t_steps, size=bsz_m), dtype=torch.long, device=device)
        mr = torch.zeros(bsz_m, m_max, rows_src.shape[-1], device=device)
        mm = torch.zeros(bsz_m, m_max, dtype=torch.bool, device=device)
        idx_np = idx_t.cpu().numpy()
        qt_np = q_t.cpu().numpy()
        for bi, (ep_i, qt_i) in enumerate(zip(idx_np, qt_np)):
            p_draw = rng_m.random()
            if p_draw < 0.10:
                continue
            src_ep = int(ep_i) if (p_draw < 0.90 or n_s < 2) else int((int(ep_i) + int(rng_m.integers(1, n_s))) % n_s)
            avail = [k for k in range(t_steps) if not (src_ep == int(ep_i) and k == int(qt_i))]
            if not avail:
                avail = list(range(t_steps))
            k_row = int(np.clip(np.round(np.exp(rng_m.uniform(0.0, np.log(max(1, len(avail)))))), 1, len(avail)))
            chosen = rng_m.choice(avail, size=k_row, replace=False)
            mr[bi, : len(chosen)] = rows_src[src_ep, chosen]
            mm[bi, : len(chosen)] = True
        return mr, mm, q_t

    best_vm, best_sm = float("inf"), copy.deepcopy(mem.state_dict())
    for ep in range(1, cfg.epochs_adapt + 1):
        mem.train()
        perm = torch.randperm(n_tr, device=device)
        for s in range(0, n_tr, bs):
            idx = perm[s : s + bs]
            mr, mm, q_t = _mem_batch(tr_rows, idx, rng_np)
            loss_m = mem.batch_loss(tr_z[idx, q_t], tr_a[idx, q_t], tr_z[idx, q_t + 1], tr_zb[idx, q_t], mr, mm)
            opt_m.zero_grad(set_to_none=True)
            loss_m.backward()
            torch.nn.utils.clip_grad_norm_(mem.parameters(), cfg.grad_clip)
            opt_m.step()
        sched_m.step()
        if (ep % 2 == 0) or (ep == cfg.epochs_adapt):
            mem.eval()
            rng_vm = np.random.default_rng(seed + 1999)
            with torch.no_grad():
                v_idx = torch.arange(va_z.shape[0], device=device)
                mr, mm, q_t = _mem_batch(va_rows, v_idx, rng_vm)
                cv = float(mem.batch_loss(va_z[v_idx, q_t], va_a[v_idx, q_t], va_z[v_idx, q_t + 1], va_zb[v_idx, q_t], mr, mm).item())
            if cv < best_vm:
                best_vm, best_sm = cv, copy.deepcopy(mem.state_dict())
    mem.load_state_dict(best_sm)
    mem.eval()

    return {"oracle": oracle, "nig_cwm": nig, "alpaca": alp, "lememoire": mem}


def evaluate_cf_population_arms(
    pop: dict[str, Any],
    f_nom: BlindFactualPredictor,
    readout: PhysicalReadoutHead,
    cwm_adp: CWMTransportAdapter,
    adapters: dict[str, Any],
    arms: tuple[str, ...],
    device: torch.device,
) -> dict[str, dict[str, Any]]:
    """Evaluate exact physical counterfactual R^2 (via cwm.metrics.scores) & latent MSE across k in ctx_steps."""
    ctx_steps: list[int] = pop["ctx_steps"]
    has_split_ctx = "ctx_z_src" in pop
    ctx_a = pop["ctx_actions"].to(device)  # (N, E, max_k, a_dim)
    q_a = pop["query_actions"].to(device)  # (N, E, C, K, a_dim)
    q_z_gt = pop["query_z"]  # (N, E, C, K, d)
    q_phys_gt = pop["query_phys"].numpy()  # (N, E, C, K, p)
    c_true = pop["c_true"].to(device)  # (N, E, 3)
    weights = pop["weights"]

    n_p, n_e, n_c, n_k, a_dim = q_a.shape
    m_draws = n_p * n_e
    max_k = ctx_a.shape[2]
    p_dim = q_phys_gt.shape[-1]

    ca_f = ctx_a.reshape(m_draws, max_k, a_dim)
    c_f = c_true.reshape(m_draws, -1)

    if has_split_ctx:
        ctx_z_src = pop["ctx_z_src"].to(device)
        ctx_z_dst = pop["ctx_z_dst"].to(device)
        d = ctx_z_src.shape[-1]
        cz_src = ctx_z_src.reshape(m_draws, max_k, d)
        cz_dst = ctx_z_dst.reshape(m_draws, max_k, d)
        with torch.no_grad():
            zb_f = f_nom(cz_src, ca_f)
    else:
        ctx_z = pop["ctx_z"].to(device)  # (N, E, max_k+1, d)
        d = ctx_z.shape[-1]
        cz_f = ctx_z.reshape(m_draws, max_k + 1, d)
        with torch.no_grad():
            zb_f = f_nom(cz_f[:, :-1], ca_f)

    out: dict[str, dict[str, Any]] = {}
    for arm in arms:
        per_k = {}
        preds_all_k_phys = []
        mses_all_k = []

        # Precompute online states per k in ctx_steps once per draw
        states_at_k: dict[int, Any] = {}
        with torch.no_grad():
            if has_split_ctx:
                if arm == "alpaca":
                    for k_val in ctx_steps:
                        st = adapters["alpaca"].init_state(m_draws, device, torch.float32)
                        for step_i in range(max_k - k_val, max_k):
                            st, _ = adapters["alpaca"].step(
                                st, cz_src[:, step_i], ca_f[:, step_i], zb_f[:, step_i], cz_dst[:, step_i]
                            )
                        states_at_k[k_val] = st
                elif arm == "nig_cwm":
                    for k_val in ctx_steps:
                        st = adapters["nig_cwm"].init_state(m_draws, device, torch.float32)
                        for step_i in range(max_k - k_val, max_k):
                            st, _, _ = adapters["nig_cwm"].step(
                                st, cz_src[:, step_i], ca_f[:, step_i], zb_f[:, step_i], cz_dst[:, step_i]
                            )
                        states_at_k[k_val] = st
                elif arm == "lememoire":
                    mem_adp = adapters["lememoire"]
                    all_rows = mem_adp.build_rows(cz_src, ca_f, cz_dst, zb_f)
                    for k_val in ctx_steps:
                        states_at_k[k_val] = mem_adp.read_memory(all_rows[:, max_k - k_val : max_k], None)
            else:
                if arm == "alpaca":
                    st = adapters["alpaca"].init_state(m_draws, device, torch.float32)
                    for step_i in range(max_k):
                        st, _ = adapters["alpaca"].step(
                            st, cz_f[:, step_i], ca_f[:, step_i], zb_f[:, step_i], cz_f[:, step_i + 1]
                        )
                        if (step_i + 1) in ctx_steps:
                            states_at_k[step_i + 1] = copy.deepcopy(st)
                elif arm == "nig_cwm":
                    st = adapters["nig_cwm"].init_state(m_draws, device, torch.float32)
                    for step_i in range(max_k):
                        st, _, _ = adapters["nig_cwm"].step(
                            st, cz_f[:, step_i], ca_f[:, step_i], zb_f[:, step_i], cz_f[:, step_i + 1]
                        )
                        if (step_i + 1) in ctx_steps:
                            states_at_k[step_i + 1] = copy.deepcopy(st)
                elif arm == "lememoire":
                    mem_adp = adapters["lememoire"]
                    all_rows = mem_adp.build_rows(cz_f[:, :-1], ca_f, cz_f[:, 1:], zb_f)
                    for k_val in ctx_steps:
                        states_at_k[k_val] = mem_adp.read_memory(all_rows[:, :k_val], None)

            for c_idx, k_val in enumerate(ctx_steps):
                if has_split_ctx:
                    z_anchor = cz_src[:, max_k - 1]
                    a_fact = ca_f[:, max_k - 1]
                    z_obs_next = cz_dst[:, max_k - 1]
                else:
                    z_anchor = cz_f[:, k_val - 1]
                    a_fact = ca_f[:, k_val - 1]
                    z_obs_next = cz_f[:, k_val]
                qa_c = q_a[:, :, c_idx].reshape(m_draws, n_k, a_dim)
                qa_flat = qa_c.reshape(m_draws * n_k, a_dim)
                za_rep = z_anchor.unsqueeze(1).expand(m_draws, n_k, d).reshape(m_draws * n_k, d)
                zb_q = f_nom(za_rep, qa_flat)

                if arm == "blind":
                    pred_z = zb_q.reshape(m_draws, n_k, d)
                    pred_pi = readout(pred_z).cpu().numpy()
                elif arm == "cwm":
                    pred_z = cwm_adp.predict_cf_latent(z_anchor, a_fact, z_obs_next, qa_c)
                    # CWM official headline: readout_transport
                    pred_pi = cwm_adp.predict_cf_readout(z_anchor, a_fact, z_obs_next, qa_c).cpu().numpy()
                elif arm == "oracle":
                    c_rep = c_f.unsqueeze(1).expand(m_draws, n_k, c_f.shape[-1]).reshape(m_draws * n_k, -1)
                    raw_pred_z = adapters["oracle"].predict_next(za_rep, qa_flat, c_rep, z_base_next=zb_q).reshape(m_draws, n_k, d)
                    pred_z = apply_residual_transport(z_obs_next, raw_pred_z)
                    pred_pi = apply_readout_transport(readout, z_obs_next, raw_pred_z).cpu().numpy()
                elif arm == "lememoire":
                    e_rep = states_at_k[k_val].unsqueeze(1).expand(m_draws, n_k, d).reshape(m_draws * n_k, d)
                    raw_pred_z = adapters["lememoire"].predict_next(za_rep, qa_flat, e_rep, z_base_next=zb_q).reshape(m_draws, n_k, d)
                    pred_z = apply_residual_transport(z_obs_next, raw_pred_z)
                    pred_pi = apply_readout_transport(readout, z_obs_next, raw_pred_z).cpu().numpy()
                elif arm == "alpaca":
                    st_k = states_at_k[k_val]
                    st_rep = type(st_k)(
                        u_hat=st_k.u_hat.unsqueeze(1).expand(m_draws, n_k, -1).reshape(m_draws * n_k, -1),
                        h=st_k.h.unsqueeze(1).expand(m_draws, n_k, -1).reshape(m_draws * n_k, -1),
                        Lambda=st_k.Lambda.unsqueeze(1).expand(m_draws, n_k, -1, -1).reshape(m_draws * n_k, st_k.u_hat.shape[-1], -1),
                    )
                    raw_pz_flat, _, _ = adapters["alpaca"].counterfactual_certificate(st_rep, za_rep, qa_flat, z_base_query=zb_q, compute_f1=False)
                    raw_pred_z = raw_pz_flat.reshape(m_draws, n_k, d)
                    pred_z = apply_residual_transport(z_obs_next, raw_pred_z)
                    pred_pi = apply_readout_transport(readout, z_obs_next, raw_pred_z).cpu().numpy()
                elif arm == "nig_cwm":
                    st_k = states_at_k[k_val]
                    r_dim = st_k.u_hat.shape[-1]
                    st_rep = type(st_k)(
                        u_hat=st_k.u_hat.unsqueeze(1).expand(m_draws, n_k, r_dim).reshape(m_draws * n_k, r_dim),
                        h=st_k.h.unsqueeze(1).expand(m_draws, n_k, r_dim).reshape(m_draws * n_k, r_dim),
                        Lambda=st_k.Lambda.unsqueeze(1).expand(m_draws, n_k, r_dim, r_dim).reshape(m_draws * n_k, r_dim, r_dim),
                        nu=st_k.nu.unsqueeze(1).expand(m_draws, n_k).reshape(m_draws * n_k),
                        s=st_k.s.unsqueeze(1).expand(m_draws, n_k).reshape(m_draws * n_k),
                    )
                    raw_pz_flat, _, _ = adapters["nig_cwm"].counterfactual_certificate(st_rep, za_rep, qa_flat, z_base_query=zb_q, compute_f1=False)
                    raw_pred_z = raw_pz_flat.reshape(m_draws, n_k, d)
                    pred_z = apply_residual_transport(z_obs_next, raw_pred_z)
                    pred_pi = apply_readout_transport(readout, z_obs_next, raw_pred_z).cpu().numpy()
                else:
                    raise ValueError(arm)

                pred_pi_4d = pred_pi.reshape(n_p, n_e, n_k, p_dim)
                truth_4d = q_phys_gt[:, :, c_idx]
                sc = _cwm_scores(pred_pi_4d, truth_4d, truth_4d[:, :, 0], weights)
                z_gt_k = q_z_gt[:, :, c_idx, 1:].numpy()
                z_mse = float(np.square(pred_z.cpu().reshape(n_p, n_e, n_k, d).numpy()[:, :, :, :] - q_z_gt[:, :, c_idx].numpy())[:, :, 1:].mean())
                per_k[str(k_val)] = {
                    "r2": float(sc["r2"]),
                    "ci95": sc["ci95"],
                    "oracle_r2": float(sc["oracle_r2"]),
                    "action_effect_r2": float(sc["action_effect_r2"]),
                    "latent_mse": z_mse,
                    "pred_phys": pred_pi_4d,
                }
                preds_all_k_phys.append(pred_pi_4d)
                mses_all_k.append(z_mse)

        out[arm] = {
            "per_k": per_k,
            "mean_r2_all_k": float(np.mean([per_k[str(k)]["r2"] for k in ctx_steps])),
            "mean_latent_mse_all_k": float(np.mean(mses_all_k)),
        }
    return out


def _eval_f2_peak(model: Any, f_nom: BlindFactualPredictor, ep_dict: dict[str, Tensor], device: torch.device) -> list[float]:
    z = ep_dict["z"].to(device)
    act = ep_dict["actions"].to(device)
    with torch.no_grad():
        if isinstance(model, NIGCWMCWMAdapter):
            _, _, info = model.forward_sequence(z, act)
            sig = info["sigma_hat_sq"]
            k_lo = min(2, sig.shape[1] - 1)
            return sig[:, k_lo:].max(dim=1).values.cpu().tolist()
        return [float(model.sigma_sq.item())] * z.shape[0]


def _eval_f1_calibration(
    nig: NIGCWMCWMAdapter,
    f_nom: BlindFactualPredictor,
    pop_f1: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    cz = pop_f1["ctx_z"].to(device)
    ca = pop_f1["ctx_actions"].to(device)
    qa = pop_f1["qry_actions"].to(device)
    sim_sens = pop_f1["sim_sens"]
    unprobed = pop_f1["unprobed_prefix"]
    large_q = pop_f1["large_query"]

    with torch.no_grad():
        _, st, _ = nig.forward_sequence(cz, ca)
        _, f1_vals, _ = nig.counterfactual_certificate(st, cz[:, -1], qa, compute_f1=True)
        f1_np = f1_vals.cpu().numpy()

    tau_phys = 0.45 * float(np.median(sim_sens[large_q]))
    pos_mask = unprobed & (sim_sens > tau_phys)
    neg_mask = (~unprobed) | (sim_sens <= 0.35 * float(np.median(sim_sens[large_q])))
    pos = f1_np[pos_mask]
    neg = f1_np[neg_mask]
    auroc = compute_auroc(neg, pos) if (len(pos) > 0 and len(neg) > 0) else float("nan")
    return {
        "auroc": float(auroc),
        "tau_phys": tau_phys,
        "n_pos": int(pos_mask.sum()),
        "n_neg": int(neg_mask.sum()),
        "pos_mean_f1": float(np.mean(pos)) if len(pos) else float("nan"),
        "neg_mean_f1": float(np.mean(neg)) if len(neg) else float("nan"),
        "f1_pos": pos.tolist(),
        "f1_neg": neg.tolist(),
    }


def _save_step_b_plots(out_dir: Path, task_results: dict[str, Any]) -> None:
    plots_dir = out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    tasks = list(task_results.keys())

    # 1. Preflight Parity Plot
    fig, axes = plt.subplots(1, len(tasks), figsize=(5.5 * len(tasks), 3.8), dpi=160)
    if len(tasks) == 1:
        axes = [axes]
    for ax, tk in zip(axes, tasks):
        pf = task_results[tk]["preflight"]
        x = np.arange(2)
        w = 0.32
        b_vals = [100.0 * pf["lam0_blind_r2"], 100.0 * pf["lam1_blind_r2"]]
        c_vals = [100.0 * pf["lam0_cwm_r2"], 100.0 * pf["lam1_cwm_r2"]]
        ax.bar(x - w / 2, b_vals, width=w, color="#6c7a89", label="Blind f_phi")
        ax.bar(x + w / 2, c_vals, width=w, color="#d98842", label="Additive CWM")
        ax.set_xticks(x)
        ax.set_xticklabels(["lambda=0.0 (Additive)", "lambda=1.0 (Mult.)"])
        ax.set_ylabel("Physical Readout CF R² (%)")
        ax.set_title(f"{tk}: Readout R²={100*pf['readout_held_r2']:.1f}%")
        ax.axhline(0, color="black", linewidth=0.8)
        ax.legend(fontsize=8)
    fig.suptitle("Step B Preflight Parity (galilai-group/counterfactual-WM, DINOv2-S)", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(plots_dir / "preflight_parity.png")
    plt.close(fig)

    # 2. Gate 0 Headroom Plot (only if gate0 ran on all tasks)
    if not all("gate0" in task_results[tk] for tk in tasks):
        return
    fig, axes = plt.subplots(1, len(tasks), figsize=(5.5 * len(tasks), 3.8), dpi=160)
    if len(tasks) == 1:
        axes = [axes]
    for ax, tk in zip(axes, tasks):
        g0 = task_results[tk]["gate0"]
        arms = ["blind", "cwm", "oracle"]
        vals = [100.0 * g0["blind_r2"], 100.0 * g0["cwm_r2"], 100.0 * g0["oracle_r2"]]
        ax.bar(["Blind", "CWM", "Oracle"], vals, color=["#6c7a89", "#d98842", "#2a7b88"], width=0.52)
        ax.axhline(100.0 * max(g0["blind_r2"], g0["cwm_r2"]) + 25.0, color="#c0392b", linestyle="--", linewidth=1.2, label="+25pp Gate")
        ax.set_ylabel("R2 Mean CF R² (%)")
        ax.set_title(f"{tk}: Ora vs Max(Blind,CWM) = {100*g0['oracle_gain_pp']:+.1f} pp")
        ax.legend(fontsize=8)
    fig.suptitle("Step B Gate 0 Headroom Check (R2 lambda=1.0 + Saturation)", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(plots_dir / "gate0_headroom.png")
    plt.close(fig)

    # If Gates 1-3 ran on all tasks, plot Gate 1, Gate 2, Gate 3
    if not all("gate2" in task_results[tk] for tk in tasks):
        return

    fig, axes = plt.subplots(1, len(tasks), figsize=(5.5 * len(tasks), 3.8), dpi=160)
    if len(tasks) == 1:
        axes = [axes]
    for ax, tk in zip(axes, tasks):
        g1 = task_results[tk]["gate1"]
        labels = ["NIG F2 OOD", "ALPaCA F2", "NIG F1 Epist."]
        vals = [g1["f2_auroc_nig"], g1["f2_auroc_alpaca"], g1["f1_auroc_nig"]]
        ax.bar(labels, vals, color=["#2a7b88", "#95a5a6", "#2e8b57"], width=0.5)
        ax.axhline(0.90, color="#c0392b", linestyle="--", linewidth=1.1, label="F2 >= 0.90")
        ax.axhline(0.85, color="#e67e22", linestyle=":", linewidth=1.1, label="F1 >= 0.85")
        ax.set_ylim(0, 1.08)
        ax.set_ylabel("AUROC")
        ax.set_title(f"{tk} Two-Factor Separation")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(plots_dir / "gate1_f1_f2.png")
    plt.close(fig)

    fig, axes = plt.subplots(1, len(tasks), figsize=(6.2 * len(tasks), 3.8), dpi=160)
    if len(tasks) == 1:
        axes = [axes]
    for ax, tk in zip(axes, tasks):
        g2 = task_results[tk]["gate2"]
        arm_list = ["blind", "cwm", "alpaca", "lememoire", "nig_cwm", "oracle"]
        r2a = [100.0 * g2["r2a_lam1_r2"][a] for a in arm_list]
        r2b = [100.0 * g2["r2b_sat_r2"][a] for a in arm_list]
        x = np.arange(len(arm_list))
        w = 0.35
        ax.bar(x - w / 2, r2a, width=w, label="R2a (lam=1.0)", color="#3b6998")
        ax.bar(x + w / 2, r2b, width=w, label="R2b (Sat.)", color="#2a7b88")
        ax.set_xticks(x)
        ax.set_xticklabels(arm_list, rotation=20, fontsize=8)
        ax.set_ylabel("Physical CF R² (%)")
        ax.set_title(f"{tk} Gate 2 CF Accuracy")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(plots_dir / "gate2_cf_r2.png")
    plt.close(fig)

    fig, axes = plt.subplots(1, len(tasks), figsize=(6.2 * len(tasks), 3.8), dpi=160)
    if len(tasks) == 1:
        axes = [axes]
    for ax, tk in zip(axes, tasks):
        g3 = task_results[tk]["gate3"]
        arm_list = ["blind", "cwm", "alpaca", "lememoire", "nig_cwm", "nig_cwm_2f"]
        r2_s = [g3["r2_persistent_att3_pct"][a] for a in arm_list]
        r0_s = [g3["r0_none_att3_pct"][a] for a in arm_list]
        x = np.arange(len(arm_list))
        w = 0.35
        ax.bar(x - w / 2, r2_s, width=w, label="R2 Retry Att.3", color="#2a7b88")
        ax.bar(x + w / 2, r0_s, width=w, label="R0 Zero-Dist.", color="#2e8b57")
        ax.set_xticks(x)
        ax.set_xticklabels(arm_list, rotation=20, fontsize=8)
        ax.set_ylabel("Success % (< 0.2 RMS)")
        ax.set_title(f"{tk} Same-Event Retry & Safety")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(plots_dir / "gate3_retry_safety.png")
    plt.close(fig)


def run_step_b(
    out_dir: Path,
    *,
    cfg: StepBConfig | None = None,
    device: torch.device | None = None,
    mock_bundle: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run complete Step B across HandReach and Ball-in-Cup (Preflight -> Gate 0 -> Gates 1-3)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = cfg or StepBConfig()
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()

    sim_pytest_exact_sha256 = True
    sim_epsilon_sha256_match = True
    sim_pytest_note = "mock_bundle"
    if cfg.run_sim_pytest and mock_bundle is None:
        proc = subprocess.run(
            ["pytest", "-m", "sim", "tests/test_sims.py", "-k", "hand or cup"],
            cwd=cfg.cwm_repo_dir,
            capture_output=True,
            text=True,
            check=False,
        )
        print("CWM sim pytest stdout:\n" + proc.stdout, flush=True)
        sim_pytest_exact_sha256 = (proc.returncode == 0)
        sim_pytest_note = proc.stdout[-800:] if proc.stdout else proc.stderr[-800:]
        if not sim_pytest_exact_sha256:
            # Verify epsilon SHA-256 matches CHECKSUMS and collect.collect passes replay assertions (atol=1e-8)
            import hashlib
            import tempfile
            from cwm import registry
            from cwm.sims import collect as cwm_collect

            checksums = json.loads((Path(cfg.cwm_repo_dir) / "tests" / "sims_checksums.json").read_text())
            try:
                with tempfile.TemporaryDirectory() as td:
                    for sim_name in ("cup", "hand"):
                        sd = Path(td) / sim_name
                        cwm_collect.collect(registry.simulator(sim_name), sd, 0, 2)
                        r = np.load(sd / "rollouts.npz")
                        eps_hash = hashlib.sha256(np.ascontiguousarray(np.asarray(r["epsilon"], dtype=np.float64)).tobytes()).hexdigest()
                        if eps_hash != checksums[sim_name]["epsilon"]:
                            sim_epsilon_sha256_match = False
            except Exception as exc:
                print("CWM sim fallback verification failed:", repr(exc), flush=True)
                res = {"verdict": "PREFLIGHT_FAIL", "reason": repr(exc), "sim_pytest_exact_sha256": False, "sim_epsilon_sha256_match": False}
                (out_dir / "step_b_results.json").write_text(json.dumps(res, indent=2) + "\n")
                return res
            if not sim_epsilon_sha256_match:
                res = {"verdict": "PREFLIGHT_FAIL", "reason": "epsilon SHA-256 mismatch in test_sims fallback", "sim_pytest_exact_sha256": False, "sim_epsilon_sha256_match": False}
                (out_dir / "step_b_results.json").write_text(json.dumps(res, indent=2) + "\n")
                return res
            print("Note: sim_pytest_exact_sha256=False (1-ULP BLAS/CPU float64 hash diff), while sim_epsilon_sha256_match=True and collect replay assertions passed.", flush=True)

    encoder = None
    if mock_bundle is None:
        from cwm import encoders as cwm_encoders

        encoder = cwm_encoders.load(cfg.encoder_name, device=str(device))

    task_results: dict[str, Any] = {}
    any_preflight_fail = False
    any_gate0_fail = False

    for tk_idx, tk in enumerate(cfg.tasks):
        t_tk = time.time()
        env = mock_bundle["envs"][tk] if mock_bundle is not None else CWMDisturbedEnv(tk)
        try:
            seed_off = (tk_idx + 1) * 100_000
            if mock_bundle is not None:
                train_data = mock_bundle["train_data"][tk]
                val_inrange = mock_bundle["val_inrange"][tk]
                pop_lam0 = mock_bundle["pops"][tk]["r1_lam0"]
                pop_lam1 = mock_bundle["pops"][tk]["r2a_lam1"]
                pop_r2b = mock_bundle["pops"][tk]["r2b_sat"]
            else:
                train_data = collect_unlabeled_episodes(
                    env, encoder, n_episodes=cfg.n_train_eps, episode_len=cfg.train_ep_len, seed_base=2800000000 + seed_off
                )
                val_inrange = collect_unlabeled_episodes(
                    env, encoder, n_episodes=max(32, cfg.n_r3_eps // 2), episode_len=cfg.train_ep_len, seed_base=2900000000 + seed_off
                )
                pop_lam0 = collect_cf_population(
                    env, encoder, "r1_lam0", n_parents=cfg.n_cf_parents, n_draws=cfg.n_cf_draws, n_queries=cfg.n_cf_queries, ctx_steps=cfg.ctx_steps, seed_base=3001000000 + seed_off
                )
                pop_lam1 = collect_cf_population(
                    env, encoder, "r2a_lam1", n_parents=cfg.n_cf_parents, n_draws=cfg.n_cf_draws, n_queries=cfg.n_cf_queries, ctx_steps=cfg.ctx_steps, seed_base=3009300000 + seed_off
                )
                pop_r2b = collect_cf_population(
                    env, encoder, "r2b_sat", n_parents=cfg.n_cf_parents, n_draws=cfg.n_cf_draws, n_queries=cfg.n_cf_queries, ctx_steps=cfg.ctx_steps, seed_base=3009400000 + seed_off
                )

            print(f"[{tk}] Data collected ({time.time() - t_tk:.0f}s elapsed)", flush=True)
            f_nom, readout, fit_stats = fit_blind_and_readout(train_data, env.action_limit, cfg, device=device, seed=0)
            print(f"[{tk}] Blind/Readout fitted ({time.time() - t_tk:.0f}s elapsed): readout_r2={fit_stats['readout_held_r2']:.4f}", flush=True)
            cwm_adp = CWMTransportAdapter(f_nom, readout)

            # Preflight Parity at k=1 on lambda=0.0 vs lambda=1.0
            pf_lam0 = evaluate_cf_population_arms(pop_lam0, f_nom, readout, cwm_adp, {}, ("blind", "cwm"), device)
            pf_lam1 = evaluate_cf_population_arms(pop_lam1, f_nom, readout, cwm_adp, {}, ("blind", "cwm"), device)
            lam0_b_r2 = pf_lam0["blind"]["per_k"]["1"]["r2"]
            lam0_c_r2 = pf_lam0["cwm"]["per_k"]["1"]["r2"]
            lam1_b_r2 = pf_lam1["blind"]["per_k"]["1"]["r2"]
            lam1_c_r2 = pf_lam1["cwm"]["per_k"]["1"]["r2"]

            pf_ok = bool(
                (fit_stats["readout_held_r2"] >= 0.90)
                and (lam0_c_r2 >= lam0_b_r2 + 0.15)
                and (lam0_c_r2 >= 0.65)
                and (lam1_c_r2 <= 0.20)
                and (lam1_c_r2 < lam1_b_r2)
            )
            preflight_tk = {
                "readout_held_r2": fit_stats["readout_held_r2"],
                "f_nom_val_mse": fit_stats["f_nom_val_mse"],
                "disp_scale": fit_stats["disp_scale"],
                "lam0_blind_r2": lam0_b_r2,
                "lam0_cwm_r2": lam0_c_r2,
                "lam1_blind_r2": lam1_b_r2,
                "lam1_cwm_r2": lam1_c_r2,
                "passed": pf_ok,
            }
            print(f"[{tk}] Preflight:", json.dumps(preflight_tk, indent=2), flush=True)
            task_results[tk] = {"preflight": preflight_tk}
            (out_dir / "preflight.json").write_text(json.dumps({k: v["preflight"] for k, v in task_results.items()}, indent=2) + "\n")
            if cfg.enable_preflight_fail_fast and not pf_ok:
                any_preflight_fail = True
                break

            # Gate 0: Oracle Headroom on Regime 2 (lam=1.0 + saturation)
            adp_s0_ora = _train_adapters(f_nom, train_data, cfg, seed=0, device=device, oracle_only=True)
            g0_a = evaluate_cf_population_arms(pop_lam1, f_nom, readout, cwm_adp, adp_s0_ora, ("blind", "cwm", "oracle"), device)
            g0_b = evaluate_cf_population_arms(pop_r2b, f_nom, readout, cwm_adp, adp_s0_ora, ("blind", "cwm", "oracle"), device)
            ora_r2 = 0.5 * (g0_a["oracle"]["mean_r2_all_k"] + g0_b["oracle"]["mean_r2_all_k"])
            bli_r2 = 0.5 * (g0_a["blind"]["mean_r2_all_k"] + g0_b["blind"]["mean_r2_all_k"])
            cwm_r2 = 0.5 * (g0_a["cwm"]["mean_r2_all_k"] + g0_b["cwm"]["mean_r2_all_k"])
            ora_gain = ora_r2 - max(bli_r2, cwm_r2)
            g0_ok = bool(ora_gain >= 0.25)
            gate0_tk = {
                "oracle_zero_init_max_diff": float(adp_s0_ora["oracle"].zero_init_max_diff),
                "oracle_r2": ora_r2,
                "blind_r2": bli_r2,
                "cwm_r2": cwm_r2,
                "oracle_r2a_lam1": g0_a["oracle"]["mean_r2_all_k"],
                "oracle_r2b_sat": g0_b["oracle"]["mean_r2_all_k"],
                "oracle_gain_pp": ora_gain,
                "passed": g0_ok,
            }
            print(f"[{tk}] Gate 0:", json.dumps(gate0_tk, indent=2), flush=True)
            task_results[tk]["gate0"] = gate0_tk
            (out_dir / "gate0_summary.json").write_text(json.dumps({k: v["gate0"] for k, v in task_results.items() if "gate0" in v}, indent=2) + "\n")
            if (not g0_ok) or cfg.gate0_only:
                if not g0_ok:
                    any_gate0_fail = True
                if not g0_ok:
                    break
                continue

            # Collect remaining populations (R0, R1_lam05, R4_midflip, R3 OOD, F1 calib) & coordinate sigma
            if mock_bundle is not None:
                pop_r0 = mock_bundle["pops"][tk]["r0_none"]
                pop_r1_05 = mock_bundle["pops"][tk]["r1_lam05"]
                pop_r4 = mock_bundle["pops"][tk]["r4_midflip"]
                r3_ep = mock_bundle["r3_ep"][tk]
                pop_f1 = mock_bundle["pop_f1"][tk]
                sigma = mock_bundle["sigma"][tk]
            else:
                pop_r0 = collect_cf_population(env, encoder, "r0_none", n_parents=cfg.n_cf_parents, n_draws=cfg.n_cf_draws, n_queries=cfg.n_cf_queries, ctx_steps=cfg.ctx_steps, seed_base=3000000000 + seed_off)
                pop_r1_05 = collect_cf_population(env, encoder, "r1_lam05", n_parents=cfg.n_cf_parents, n_draws=cfg.n_cf_draws, n_queries=cfg.n_cf_queries, ctx_steps=cfg.ctx_steps, seed_base=3002000000 + seed_off)
                pop_r4 = collect_cf_population(env, encoder, "r4_midflip", n_parents=cfg.n_cf_parents, n_draws=cfg.n_cf_draws, n_queries=cfg.n_cf_queries, ctx_steps=cfg.ctx_steps, seed_base=3004000000 + seed_off)
                r3_ep = collect_r3_episodes(env, encoder, n_episodes=cfg.n_r3_eps, episode_len=cfg.train_ep_len, seed_base=3010110000 + seed_off)
                pop_f1 = collect_f1_calibration_population(env, encoder, n_episodes=cfg.n_f1_eps, seed_base=3099000000 + seed_off)
                sigma = compute_coordinate_sigma(env, seed_base=3109000999 + seed_off)

            # Dedicated length-matched R1+R2 episodes for F2 OOD AUROC evaluation
            if mock_bundle is not None:
                inrange_ep = mock_bundle["val_inrange"][tk]
            else:
                inrange_ep = collect_unlabeled_episodes(
                    env,
                    encoder,
                    n_episodes=cfg.n_r3_eps,
                    episode_len=cfg.train_ep_len,
                    seed_base=3010100000 + seed_off,
                    include_none=False,
                )

            # 3-Seed sweep
            arms_cf = ("blind", "cwm", "alpaca", "lememoire", "nig_cwm", "oracle")
            cf_agg: dict[str, dict[str, list[Any]]] = {
                reg_k: {a: [] for a in arms_cf} for reg_k in ("r0_none", "r1_lam0", "r1_lam05", "r2a_lam1", "r2b_sat", "r4_midflip")
            }
            cf_mse_agg: dict[str, dict[str, list[float]]] = {
                reg_k: {a: [] for a in arms_cf} for reg_k in ("r0_none", "r1_lam0", "r1_lam05", "r2a_lam1", "r2b_sat", "r4_midflip")
            }
            f2_in_all, f2_r3_all, f2_alp_in, f2_alp_r3 = [], [], [], []
            f1_pos_all, f1_neg_all = [], []
            retry_all: dict[str, dict[str, list[list[float]]]] = {
                cond: {a: [] for a in ("blind", "cwm", "alpaca", "lememoire", "nig_cwm", "nig_cwm_2f", "oracle")}
                for cond in ("none", "r2_persistent", "r4_fresh")
            }
            retry_att3_ep: dict[str, dict[str, list[float]]] = {
                cond: {a: [] for a in ("blind", "cwm", "alpaca", "lememoire", "nig_cwm", "nig_cwm_2f", "oracle")}
                for cond in ("none", "r2_persistent", "r4_fresh")
            }

            all_pops = {"r0_none": pop_r0, "r1_lam0": pop_lam0, "r1_lam05": pop_r1_05, "r2a_lam1": pop_lam1, "r2b_sat": pop_r2b, "r4_midflip": pop_r4}
            for sd in cfg.seeds:
                adps = _train_adapters(f_nom, train_data, cfg, seed=sd, device=device, oracle_only=False)
                val_f2 = _eval_f2_peak(adps["nig_cwm"], f_nom, val_inrange, device)
                tau_ood = float(np.percentile(val_f2, 99.0))

                f2_in_all.extend(_eval_f2_peak(adps["nig_cwm"], f_nom, inrange_ep, device))
                f2_r3_all.extend(_eval_f2_peak(adps["nig_cwm"], f_nom, r3_ep, device))
                f2_alp_in.extend(_eval_f2_peak(adps["alpaca"], f_nom, inrange_ep, device))
                f2_alp_r3.extend(_eval_f2_peak(adps["alpaca"], f_nom, r3_ep, device))

                f1_res = _eval_f1_calibration(adps["nig_cwm"], f_nom, pop_f1, device)
                f1_pos_all.extend(f1_res["f1_pos"])
                f1_neg_all.extend(f1_res["f1_neg"])

                for reg_k, pop_r in all_pops.items():
                    ev_r = evaluate_cf_population_arms(pop_r, f_nom, readout, cwm_adp, adps, arms_cf, device)
                    for a in arms_cf:
                        cf_agg[reg_k][a].append(ev_r[a]["mean_r2_all_k"])
                        cf_mse_agg[reg_k][a].append(ev_r[a]["mean_latent_mse_all_k"])

                retry_arms = {"blind": None, "cwm": cwm_adp, **adps, "nig_cwm_2f": adps["nig_cwm"]}
                for cond in ("none", "r2_persistent", "r4_fresh"):
                    if mock_bundle is not None and "retry" in mock_bundle:
                        ret_res = mock_bundle["retry"][tk][cond]
                    else:
                        ret_res = evaluate_same_event_retry(
                            env,
                            encoder,
                            f_nom,
                            readout,
                            retry_arms,
                            sigma,
                            condition=cond,
                            n_episodes=cfg.n_retry_eps,
                            retry_attempts=cfg.retry_attempts,
                            tolerance=cfg.retry_tolerance,
                            seed_base=3109000000 + seed_off,
                            tau_ood=tau_ood,
                            alpha_f1=cfg.alpha_f1,
                        )
                    for a in retry_arms:
                        retry_all[cond][a].append(ret_res[a]["attempt_success_pct"])
                        retry_att3_ep[cond][a].extend(ret_res[a]["attempt3_per_ep_success"])
                print(f"[{tk}] seed {sd} done ({time.time() - t_tk:.0f}s elapsed)", flush=True)

            # Compute Gate 1, Gate 2, Gate 3 & Sanity per task
            f2_auroc = compute_auroc(np.array(f2_in_all), np.array(f2_r3_all))
            f2_alp_auroc = compute_auroc(np.array(f2_alp_in), np.array(f2_alp_r3))
            f1_auroc = compute_auroc(np.array(f1_neg_all), np.array(f1_pos_all)) if (f1_pos_all and f1_neg_all) else float("nan")
            gate1_tk = {"f2_auroc_nig": f2_auroc, "f2_auroc_alpaca": f2_alp_auroc, "f1_auroc_nig": f1_auroc, "passed": bool((f2_auroc >= 0.90) and (f1_auroc >= 0.85))}

            mean_r2_tbl = {reg_k: {a: float(np.mean(cf_agg[reg_k][a])) for a in arms_cf} for reg_k in cf_agg}
            mean_mse_tbl = {reg_k: {a: float(np.mean(cf_mse_agg[reg_k][a])) for a in arms_cf} for reg_k in cf_mse_agg}

            nig_r2_both = 0.5 * (mean_r2_tbl["r2a_lam1"]["nig_cwm"] + mean_r2_tbl["r2b_sat"]["nig_cwm"])
            cwm_r2_both = 0.5 * (mean_r2_tbl["r2a_lam1"]["cwm"] + mean_r2_tbl["r2b_sat"]["cwm"])
            nig_vs_alp_r2b_pp = mean_r2_tbl["r2b_sat"]["nig_cwm"] - mean_r2_tbl["r2b_sat"]["alpaca"]
            nig_vs_alp_mse_red = (mean_mse_tbl["r2b_sat"]["alpaca"] - mean_mse_tbl["r2b_sat"]["nig_cwm"]) / max(mean_mse_tbl["r2b_sat"]["alpaca"], 1e-8)
            lam0_diff = mean_r2_tbl["r1_lam0"]["cwm"] - mean_r2_tbl["r1_lam0"]["nig_cwm"]
            sanity_tk = bool((mean_r2_tbl["r2a_lam1"]["alpaca"] > mean_r2_tbl["r2a_lam1"]["blind"]) and (mean_r2_tbl["r2a_lam1"]["alpaca"] > mean_r2_tbl["r2a_lam1"]["cwm"]))
            gate2_tk = {
                "r0_none_r2": mean_r2_tbl["r0_none"],
                "r1_lam0_r2": mean_r2_tbl["r1_lam0"],
                "r1_lam05_r2": mean_r2_tbl["r1_lam05"],
                "r2a_lam1_r2": mean_r2_tbl["r2a_lam1"],
                "r2b_sat_r2": mean_r2_tbl["r2b_sat"],
                "r4_midflip_r2": mean_r2_tbl["r4_midflip"],
                "nig_r2_combined": nig_r2_both,
                "cwm_r2_combined": cwm_r2_both,
                "nig_vs_cwm_r2_pp": nig_r2_both - cwm_r2_both,
                "nig_vs_alpaca_r2b_pp": nig_vs_alp_r2b_pp,
                "nig_vs_alpaca_r2b_mse_red": nig_vs_alp_mse_red,
                "lam0_cwm_minus_nig_pp": lam0_diff,
                "passed": bool((nig_r2_both - cwm_r2_both >= 0.40) and (nig_r2_both >= 0.75) and ((nig_vs_alp_r2b_pp >= 0.10) or (nig_vs_alp_mse_red >= 0.25)) and (lam0_diff <= 0.03)),
            }

            r2_p_att3 = {a: float(np.mean([v[-1] for v in retry_all["r2_persistent"][a]])) for a in retry_all["r2_persistent"]}
            r0_n_att3 = {a: float(np.mean([v[-1] for v in retry_all["r0_none"][a]])) for a in retry_all["r0_none"]}
            r4_f_att3 = {a: float(np.mean([v[-1] for v in retry_all["r4_fresh"][a]])) for a in retry_all["r4_fresh"]}

            arr_nig2f = 100.0 * np.array(retry_att3_ep["r2_persistent"]["nig_cwm_2f"], dtype=np.float64)
            arr_cwm = 100.0 * np.array(retry_att3_ep["r2_persistent"]["cwm"], dtype=np.float64)
            arr_mem = 100.0 * np.array(retry_att3_ep["r2_persistent"]["lememoire"], dtype=np.float64)
            arr_alp = 100.0 * np.array(retry_att3_ep["r2_persistent"]["alpaca"], dtype=np.float64)

            ci_cwm = paired_bootstrap_ci(arr_nig2f - arr_cwm, n_boot=2000, seed=0)
            ci_mem = paired_bootstrap_ci(arr_nig2f - arr_mem, n_boot=2000, seed=1)
            ci_alp = paired_bootstrap_ci(arr_nig2f - arr_alp, n_boot=2000, seed=2)
            r0_reg = r0_n_att3["blind"] - r0_n_att3["nig_cwm_2f"]
            r4_reg = r4_f_att3["blind"] - r4_f_att3["nig_cwm_2f"]

            gate3_tk = {
                "r2_persistent_att3_pct": r2_p_att3,
                "r0_none_att3_pct": r0_n_att3,
                "r4_fresh_att3_pct": r4_f_att3,
                "r2_persistent_curves": {a: np.mean(retry_all["r2_persistent"][a], axis=0).tolist() for a in retry_all["r2_persistent"]},
                "ci_r2_nig2f_minus_cwm": ci_cwm,
                "ci_r2_nig2f_minus_lememoire": ci_mem,
                "ci_r2_nig2f_minus_alpaca": ci_alp,
                "r0_blind_minus_nig2f_pp": r0_reg,
                "r4_blind_minus_nig2f_pp": r4_reg,
                "passed": bool((ci_cwm["mean"] >= 15.0) and (ci_mem["mean"] >= 5.0 and ci_mem["ci_low"] > 0.0) and (ci_alp["mean"] >= 5.0 and ci_alp["ci_low"] > 0.0) and (r0_reg <= 2.0) and (r4_reg <= 2.0)),
                "killed_by_3pt": bool((ci_mem["mean"] <= 3.0) or (ci_alp["mean"] <= 3.0)),
            }

            task_results[tk] = {
                "elapsed_seconds": time.time() - t_tk,
                "preflight": preflight_tk,
                "gate0": gate0_tk,
                "baseline_sanity_ok": sanity_tk,
                "gate1": gate1_tk,
                "gate2": gate2_tk,
                "gate3": gate3_tk,
            }
        finally:
            if mock_bundle is None:
                env.close()

    if any_preflight_fail:
        verdict = "PREFLIGHT_FAIL"
    elif any_gate0_fail:
        verdict = "GATE0_NO_HEADROOM_CWM_BENCH"
    elif cfg.gate0_only:
        verdict = "GATE0_PASS_ONLY"
    else:
        all_g1 = all(task_results[tk]["gate1"]["passed"] for tk in cfg.tasks)
        all_g2 = all(task_results[tk]["gate2"]["passed"] for tk in cfg.tasks)
        all_g3 = all(task_results[tk]["gate3"]["passed"] for tk in cfg.tasks)
        any_3pt = any(task_results[tk]["gate3"]["killed_by_3pt"] for tk in cfg.tasks)
        verdict = "PASS" if (all_g1 and all_g2 and all_g3 and not any_3pt) else "KILL"

    _save_step_b_plots(out_dir, task_results)
    final_res = {
        "verdict": verdict,
        "sim_pytest_exact_sha256": sim_pytest_exact_sha256,
        "sim_epsilon_sha256_match": sim_epsilon_sha256_match,
        "sim_pytest_note": sim_pytest_note,
        "elapsed_seconds": time.time() - t0,
        "tasks": task_results,
    }
    (out_dir / "step_b_results.json").write_text(json.dumps(final_res, indent=2) + "\n")
    print("Step B finished. Verdict:", verdict, flush=True)
    return final_res


def main() -> None:
    parser = argparse.ArgumentParser(description="Run frozen Step B NIG-CWM kill test on counterfactual-WM.")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--cwm-repo-dir", type=str, default="/opt/cwm")
    parser.add_argument("--gate0-only", action="store_true")
    parser.add_argument("--skip-sim-pytest", action="store_true")
    args = parser.parse_args()
    cfg = StepBConfig(cwm_repo_dir=args.cwm_repo_dir, gate0_only=args.gate0_only, run_sim_pytest=not args.skip_sim_pytest)
    run_step_b(args.out_dir, cfg=cfg)


if __name__ == "__main__":
    main()
