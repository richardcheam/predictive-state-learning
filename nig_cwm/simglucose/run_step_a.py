"""Frozen Step A CPU runner: NIG-CWM kill test on simglucose (FDA UVA/Padova T1D)."""

from __future__ import annotations

import argparse
import copy
import json
import os
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import psutil
import torch
import torch.nn.functional as F
from torch import Tensor

from nig_cwm.simglucose.env import (
    ShiftedSimglucoseEnv,
    T1DPhysicsConfig,
    compute_glycemic_metrics,
    nominal_basal_rate,
    nominal_quest_cr_cf,
    sample_daily_meal_schedule,
    sample_t1d_regime,
)
from nig_cwm.simglucose.models import (
    ALPaCAT1DAdapter,
    CWMT1DAdapter,
    LeMemoireT1DAdapter,
    NIGCWMT1DAdapter,
    NominalT1DAdapter,
    OracleT1DAdapter,
    build_t1d_history_seq,
    build_t1d_history_step,
)
from nig_cwm.simglucose.mpc import GlycemicMPCConfig, GlycemicMPCPlanner
from nig_cwm.simglucose.sigreg_jepa import (
    FrozenT1DJEPAWrapper,
    extract_sliding_windows,
    fit_frozen_sigreg_jepa,
    normalize_action_pair,
)
from nig_cwm.synthetic_witness import compute_auroc, paired_bootstrap_ci


@dataclass
class StepAConfig:
    dt_min: int = 20
    n_steps: int = 72  # 24h at 20-min steps
    chunk_len: int = 24  # 8h training chunks
    window_len: int = 12  # 4h lookback
    cf_horizon: int = 5  # 100 min counterfactual horizon
    n_pretrain_eps: int = 120
    n_pretrain_adult_eps: int = 60
    n_probe_val_eps: int = 35
    n_nominal_cl_eps: int = 25
    n_train_eps: int = 180
    n_val_inrange_eps: int = 30
    n_eval_eps: int = 50  # R1 + R2 = 100 paired shifted eps (>= 100 per gate)
    n_g3_per_regime: int = 34  # 34*(R1+R2+R4) = 102 >= 100 shifted eps per seed
    n_r0_eps: int = 20
    epochs_jepa: int = 50
    epochs_adapt: int = 28
    batch_size: int = 64
    lr: float = 1.5e-3
    lr_backbone: float = 2e-4
    weight_decay: float = 1e-2
    grad_clip: float = 1.0
    r: int = 8
    beta: float = 0.95
    seeds: tuple[int, ...] = (0, 1, 2)
    max_rss_gb: float = 5.5
    max_runtime_min: float = 90.0
    enable_preflight_fail_fast: bool = True
    preflight_only: bool = False


def _rss_gb() -> float:
    return float(psutil.Process().memory_info().rss) / (1024.0**3)


def _check_m1_guardrail(t0: float, cfg: StepAConfig, peak_rss_box: list[float]) -> tuple[bool, str | None]:
    rss = _rss_gb()
    peak_rss_box[0] = max(peak_rss_box[0], rss)
    elapsed_min = (time.time() - t0) / 60.0
    if peak_rss_box[0] > cfg.max_rss_gb:
        return True, f"Peak RSS {peak_rss_box[0]:.2f} GB exceeded {cfg.max_rss_gb:.2f} GB cap"
    if elapsed_min > cfg.max_runtime_min:
        return True, f"Elapsed runtime {elapsed_min:.1f} min exceeded {cfg.max_runtime_min:.1f} min cap"
    return False, None


def _basal_bolus_action(
    patient_name_for_nominal: str,
    cgm: float,
    meal_g: float,
    step_idx: int,
    last_bolus_step: int,
    dt_min: int,
    rng: np.random.Generator | None = None,
    bolus_mult: float = 1.0,
) -> tuple[float, int]:
    """Clinical standard basal-bolus protocol using nominal adult CR/CF ratios (never shifted test params)."""
    cr, cf = nominal_quest_cr_cf(patient_name_for_nominal)
    basal = nominal_basal_rate(patient_name_for_nominal)
    bolus_u = 0.0
    if meal_g > 1.0:
        bolus_u += meal_g / max(cr, 1.0)
        if cgm > 155.0:
            bolus_u += (cgm - 125.0) / max(cf, 5.0)
        last_bolus_step = step_idx
    elif cgm > 185.0 and (step_idx - last_bolus_step) >= 4:
        bolus_u += 0.65 * (cgm - 130.0) / max(cf, 5.0)
        last_bolus_step = step_idx
    bolus_u *= bolus_mult
    rate = basal + bolus_u / float(dt_min)
    if rng is not None and rng.random() < 0.25:
        rate *= float(rng.uniform(0.7, 1.35))
    if cgm < 78.0:
        rate = min(rate, 0.004)
    return float(np.clip(rate, 0.0, 0.80)), last_bolus_step


def collect_simglucose_episodes(
    n_eps: int,
    regime: str,
    base_seed: int,
    cfg: StepAConfig,
    cache_path: Path | None = None,
) -> dict[str, np.ndarray]:
    """Simulate and optionally cache compact float32 episodes on disk (parallel=False, animate=False)."""
    if cache_path is not None and cache_path.is_file():
        with np.load(cache_path) as data:
            if int(data["obs"].shape[0]) == n_eps and int(data["obs"].shape[1]) == cfg.n_steps + 1:
                return {k: data[k].copy() for k in data.files}

    env = ShiftedSimglucoseEnv(dt_min=cfg.dt_min)
    rng = np.random.default_rng(base_seed)
    obs_all = np.zeros((n_eps, cfg.n_steps + 1, 3), dtype=np.float32)
    act_all = np.zeros((n_eps, cfg.n_steps, 2), dtype=np.float32)
    bg_all = np.zeros((n_eps, cfg.n_steps + 1), dtype=np.float32)
    c_all = np.zeros((n_eps, 10), dtype=np.float32)

    for ep in range(n_eps):
        sd = base_seed + ep
        p1, p2 = sample_t1d_regime(rng, regime)
        meals = sample_daily_meal_schedule(rng, n_steps=cfg.n_steps, dt_min=cfg.dt_min)
        obs0 = env.reset(seed=sd, physics=p1, random_init_bg=True)
        obs_all[ep, 0] = obs0
        bg_all[ep, 0] = env.last_bg_true
        c_all[ep] = p1.to_oracle_vector()

        last_b = -10
        # Use fixed train-adult reference if regime != nominal so unseen test patient CR/CF are never leaked!
        is_expl = regime in ("pretrain_nominal", "pretrain_adult_nominal", "train")
        ref_patient = p1.patient_name if (regime in ("nominal", "regime0_nominal") or is_expl) else "adult#001"
        cr, _ = nominal_quest_cr_cf(ref_patient)
        basal_nom = nominal_basal_rate(ref_patient)
        for k in range(cfg.n_steps):
            if p2 is not None and k == cfg.n_steps // 2:
                env.set_physics(p2)
            mg = float(meals[k])
            cgm_now = float(obs_all[ep, k, 0])
            if is_expl:
                # Deconfounded exploratory insulin policy (independent meal mult + off-meal probe boluses)
                if mg > 1.0:
                    mult = float(rng.choice([0.0, 0.25, 0.6, 1.0, 1.4, 2.0, 2.8]))
                    bolus_u = (mg / max(cr, 1.0)) * mult
                    ins_rate = float(np.clip(basal_nom + bolus_u / float(cfg.dt_min), 0.0, 0.65))
                elif cgm_now > 105.0 and rng.random() < 0.12:
                    ins_rate = float(rng.uniform(0.06, 0.35))
                else:
                    ins_rate = float(rng.choice([0.0, 0.012, 0.022, 0.038]))
                if cgm_now < 75.0:
                    ins_rate = 0.0
            else:
                ins_rate, last_b = _basal_bolus_action(
                    ref_patient,
                    cgm_now,
                    mg,
                    k,
                    last_b,
                    cfg.dt_min,
                    rng=None,
                    bolus_mult=1.0,
                )
            obs_n, info = env.step(ins_rate, announced_meal_g=mg)
            obs_all[ep, k + 1] = obs_n
            act_all[ep, k] = np.array([ins_rate, mg / float(cfg.dt_min)], dtype=np.float32)
            bg_all[ep, k + 1] = float(info["bg_true"])

    out = {"obs": obs_all, "act": act_all, "bg_true": bg_all, "c_true": c_all}
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_path, **out)
    return out


def encode_episode_batch(
    wrapper: FrozenT1DJEPAWrapper,
    ep_dict: dict[str, np.ndarray],
) -> dict[str, Tensor]:
    """Encode observable windows into raw frozen SIGReg latents + P_0 baseline + 3-frame history."""
    obs_t = torch.as_tensor(ep_dict["obs"], dtype=torch.float32)  # (N, T+1, 3)
    act_t = torch.as_tensor(ep_dict["act"], dtype=torch.float32)  # (N, T, 2)
    c_t = torch.as_tensor(ep_dict["c_true"], dtype=torch.float32)
    wins = extract_sliding_windows(obs_t, window_len=wrapper.window_len)  # (N, T+1, L, 3)
    n_eps, t_p1, l_w, ch = wins.shape
    t_steps = t_p1 - 1
    with torch.no_grad():
        z_seq = wrapper.encode_window(wins.reshape(-1, l_w, ch)).reshape(n_eps, t_p1, wrapper.embed_dim)
        a_emb = wrapper.encode_action(act_t.reshape(-1, 2)).reshape(n_eps, t_steps, wrapper.embed_dim)
        a_norm = normalize_action_pair(act_t)
        h_feat = build_t1d_history_seq(z_seq, a_norm)

        hs = wrapper.history_size
        z_nom_steps = []
        for k in range(t_steps):
            lo = max(0, k + 1 - hs)
            z_nom_steps.append(wrapper.predict_next_raw(z_seq[:, lo : k + 1], a_emb[:, lo : k + 1]))
        z_nom = torch.stack(z_nom_steps, dim=1)
    return {
        "obs": obs_t,
        "z": z_seq,
        "a_raw": act_t,
        "a_norm": a_norm,
        "a_emb": a_emb,
        "z_nom": z_nom,
        "h_feat": h_feat,
        "c_true": c_t,
    }


def make_chunk_dataset(encoded: dict[str, Tensor], chunk_len: int = 24, stride: int = 24) -> dict[str, Tensor]:
    """Slice 72-step episodes into T=24 chunks (zero leakage, piecewise-constant physics)."""
    t_total = encoded["a_raw"].shape[1]
    starts = list(range(0, max(1, t_total - chunk_len + 1), stride))
    chunks: dict[str, list[Tensor]] = {k: [] for k in ("z", "a_raw", "a_norm", "a_emb", "z_nom", "h_feat", "c_true")}
    for s in starts:
        e = s + chunk_len
        if e > t_total:
            continue
        chunks["z"].append(encoded["z"][:, s : e + 1])
        for k in ("a_raw", "a_norm", "a_emb", "z_nom", "h_feat"):
            chunks[k].append(encoded[k][:, s:e])
        chunks["c_true"].append(encoded["c_true"])
    return {k: torch.cat(v, dim=0) for k, v in chunks.items()}


def _split_train_val(data: dict[str, Tensor], train_frac: float = 0.9) -> tuple[dict[str, Tensor], dict[str, Tensor]]:
    n = data["z"].shape[0]
    if n < 2:
        return data, data
    n_tr = max(1, min(n - 1, int(round(train_frac * n))))
    return {k: v[:n_tr] for k, v in data.items()}, {k: v[n_tr:] for k, v in data.items()}


def _train_oracle_t1d(
    wrapper: FrozenT1DJEPAWrapper,
    train_data: dict[str, Tensor],
    val_data: dict[str, Tensor],
    cfg: StepAConfig,
    seed: int,
) -> OracleT1DAdapter:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 101)
    model = OracleT1DAdapter(wrapper)
    opt = torch.optim.AdamW(
        [{"params": model.head_parameters(), "lr": cfg.lr}, {"params": model.backbone_parameters(), "lr": cfg.lr_backbone}],
        weight_decay=cfg.weight_decay,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, cfg.epochs_adapt))

    tr_z, tr_ae, tr_an, tr_hf, tr_c = train_data["z"], train_data["a_emb"], train_data["a_norm"], train_data["h_feat"], train_data["c_true"]
    va_z, va_ae, va_an, va_hf, va_c = val_data["z"], val_data["a_emb"], val_data["a_norm"], val_data["h_feat"], val_data["c_true"]
    n, t_steps = tr_ae.shape[0], tr_ae.shape[1]
    t_val = min(2, max(0, t_steps - 6))
    hs = wrapper.history_size

    # Zero-init parity check: Oracle(step 0) === P_0 identically
    model.eval()
    with torch.no_grad():
        nv = min(8, va_z.shape[0])
        p_ora = model.predict_next_raw(va_z[:nv, : t_val + 1][:, -hs:], va_ae[:nv, : t_val + 1][:, -hs:], va_hf[:nv, t_val], va_c[:nv])
        p_nom = wrapper.predict_next_raw(va_z[:nv, : t_val + 1][:, -hs:], va_ae[:nv, : t_val + 1][:, -hs:])
        zero_diff = float((p_ora - p_nom).abs().max().item())
        assert zero_diff < 1e-5, f"Oracle zero-init mismatch: {zero_diff}"

    def _eval_val() -> tuple[float, float, float]:
        model.eval()
        vt, v1, v5 = [], [], []
        with torch.no_grad():
            for s in range(0, va_z.shape[0], cfg.batch_size):
                e = min(s + cfg.batch_size, va_z.shape[0])
                lt, l1, l5 = model.combined_loss(va_z[s:e], va_ae[s:e], va_an[s:e], va_hf[s:e], va_c[s:e], t_start=t_val, rollout_steps=5)
                vt.append(float(lt.item()))
                v1.append(float(l1.item()))
                v5.append(float(l5.item()))
        return float(np.mean(vt)), float(np.mean(v1)), float(np.mean(v5))

    val_init_tot, val_init_1, val_init_5 = _eval_val()
    best_val, best_1, best_5, best_ep = val_init_tot, val_init_1, val_init_5, 0
    best_state = copy.deepcopy(model.state_dict())

    for ep in range(1, cfg.epochs_adapt + 1):
        model.train()
        perm = torch.randperm(n)
        for s in range(0, n, cfg.batch_size):
            idx = perm[s : s + cfg.batch_size]
            t_st = int(rng.integers(2, max(3, t_steps - 5)))
            loss, _, _ = model.combined_loss(tr_z[idx], tr_ae[idx], tr_an[idx], tr_hf[idx], tr_c[idx], t_start=t_st, rollout_steps=5)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
        sched.step()
        if (ep % 2 == 0) or (ep == cfg.epochs_adapt):
            cv, c1, c5 = _eval_val()
            if cv < best_val:
                best_val, best_1, best_5, best_ep = cv, c1, c5, ep
                best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    model.zero_init_max_diff = zero_diff
    model.val_init_loss, model.val_best_loss = val_init_tot, best_val
    model.val_init_1step, model.val_best_1step = val_init_1, best_1
    model.val_init_5step, model.val_best_5step = val_init_5, best_5
    model.best_epoch = best_ep
    return model.eval()


def _train_nig_cwm_t1d(
    wrapper: FrozenT1DJEPAWrapper,
    train_data: dict[str, Tensor],
    val_data: dict[str, Tensor],
    cfg: StepAConfig,
    seed: int,
) -> NIGCWMT1DAdapter:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 202)
    model = NIGCWMT1DAdapter(wrapper, r=cfg.r, beta=cfg.beta)
    # Verify Delta_phi(h, 0) === 0 and non-zero init J_k
    with torch.no_grad():
        h_test = train_data["h_feat"][:4, 0]
        u_zero = torch.zeros(4, cfg.r)
        assert float(model.head.delta(h_test, u_zero).abs().max().item()) < 1e-6
    j_init = model.compute_jacobian(train_data["h_feat"][:4, 0], torch.zeros(4, cfg.r))
    assert float(j_init.norm().item()) > 1e-5, "Initial Jacobian wrt u is zero!"

    opt = torch.optim.AdamW(
        [{"params": model.head_parameters(), "lr": cfg.lr}, {"params": model.backbone_parameters(), "lr": cfg.lr_backbone}],
        weight_decay=cfg.weight_decay,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, cfg.epochs_adapt))
    tr_z, tr_ae, tr_an, tr_hf = train_data["z"], train_data["a_emb"], train_data["a_norm"], train_data["h_feat"]
    va_z, va_ae, va_an, va_hf = val_data["z"], val_data["a_emb"], val_data["a_norm"], val_data["h_feat"]
    n, t_steps = tr_ae.shape[0], tr_ae.shape[1]
    t_val = min(2, max(0, t_steps - 6))

    def _eval_val() -> float:
        model.eval()
        vals = []
        for s in range(0, va_z.shape[0], cfg.batch_size):
            e = min(s + cfg.batch_size, va_z.shape[0])
            lv, _, _ = model.forward_sequence_with_rollout(va_z[s:e], va_ae[s:e], va_an[s:e], va_hf[s:e], t_start=t_val, rollout_steps=5)
            vals.append(float(lv.detach().item()))
        return float(np.mean(vals))

    best_val = _eval_val()
    best_state = copy.deepcopy(model.state_dict())
    for ep in range(1, cfg.epochs_adapt + 1):
        model.train()
        perm = torch.randperm(n)
        for s in range(0, n, cfg.batch_size):
            idx = perm[s : s + cfg.batch_size]
            t_st = int(rng.integers(2, max(3, t_steps - 5)))
            loss, _, _ = model.forward_sequence_with_rollout(tr_z[idx], tr_ae[idx], tr_an[idx], tr_hf[idx], t_start=t_st, rollout_steps=5)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
        sched.step()
        if (ep % 2 == 0) or (ep == cfg.epochs_adapt):
            cv = _eval_val()
            if cv < best_val:
                best_val = cv
                best_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return model.eval()


def _train_alpaca_t1d(
    wrapper: FrozenT1DJEPAWrapper,
    train_data: dict[str, Tensor],
    val_data: dict[str, Tensor],
    cfg: StepAConfig,
    seed: int,
) -> ALPaCAT1DAdapter:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 303)
    model = ALPaCAT1DAdapter(wrapper, r=cfg.r, beta=cfg.beta)
    opt = torch.optim.AdamW(
        [{"params": model.head_parameters(), "lr": cfg.lr}, {"params": model.backbone_parameters(), "lr": cfg.lr_backbone}],
        weight_decay=cfg.weight_decay,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, cfg.epochs_adapt))
    tr_z, tr_ae, tr_an, tr_hf = train_data["z"], train_data["a_emb"], train_data["a_norm"], train_data["h_feat"]
    va_z, va_ae, va_an, va_hf = val_data["z"], val_data["a_emb"], val_data["a_norm"], val_data["h_feat"]
    n, t_steps = tr_ae.shape[0], tr_ae.shape[1]
    t_val = min(2, max(0, t_steps - 6))

    def _eval_val() -> float:
        model.eval()
        vals = []
        with torch.no_grad():
            for s in range(0, va_z.shape[0], cfg.batch_size):
                e = min(s + cfg.batch_size, va_z.shape[0])
                lv, _ = model.forward_sequence_with_rollout(va_z[s:e], va_ae[s:e], va_an[s:e], va_hf[s:e], t_start=t_val, rollout_steps=5)
                vals.append(float(lv.item()))
        return float(np.mean(vals))

    best_val = _eval_val()
    best_state = copy.deepcopy(model.state_dict())
    for ep in range(1, cfg.epochs_adapt + 1):
        model.train()
        perm = torch.randperm(n)
        for s in range(0, n, cfg.batch_size):
            idx = perm[s : s + cfg.batch_size]
            t_st = int(rng.integers(2, max(3, t_steps - 5)))
            loss, _ = model.forward_sequence_with_rollout(tr_z[idx], tr_ae[idx], tr_an[idx], tr_hf[idx], t_start=t_st, rollout_steps=5)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
        sched.step()
        if (ep % 2 == 0) or (ep == cfg.epochs_adapt):
            cv = _eval_val()
            if cv < best_val:
                best_val = cv
                best_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return model.eval()


def _train_lememoire_t1d(
    wrapper: FrozenT1DJEPAWrapper,
    train_data: dict[str, Tensor],
    val_data: dict[str, Tensor],
    cfg: StepAConfig,
    seed: int,
) -> LeMemoireT1DAdapter:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 404)
    model = LeMemoireT1DAdapter(wrapper)
    opt = torch.optim.AdamW(
        [{"params": model.head_parameters(), "lr": cfg.lr}, {"params": model.backbone_parameters(), "lr": cfg.lr_backbone}],
        weight_decay=cfg.weight_decay,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, cfg.epochs_adapt))

    tr_z, tr_ae, tr_zn = train_data["z"], train_data["a_emb"], train_data["z_nom"]
    va_z, va_ae, va_zn = val_data["z"], val_data["a_emb"], val_data["z_nom"]
    all_rows = torch.cat([tr_z[:, :-1], tr_ae, tr_z[:, 1:], tr_z[:, 1:] - tr_zn], dim=-1)
    va_rows = torch.cat([va_z[:, :-1], va_ae, va_z[:, 1:], va_z[:, 1:] - va_zn], dim=-1)
    n_eps, t_steps = tr_ae.shape[0], tr_ae.shape[1]
    m_max = max(2, t_steps - 5)

    def _build_mem_batch(rows_src: Tensor, idx_list: list[int], t_start: int, rng_src: np.random.Generator) -> tuple[Tensor, Tensor]:
        n_src = rows_src.shape[0]
        bsz = len(idx_list)
        mr = torch.zeros(bsz, m_max, 4 * wrapper.embed_dim)
        mm = torch.zeros(bsz, m_max, dtype=torch.bool)
        for bi, ep_i in enumerate(idx_list):
            p_draw = rng_src.random()
            if p_draw < 0.10:
                continue
            src_ep = ep_i if (p_draw < 0.90 or n_src < 2) else int((ep_i + rng_src.integers(1, n_src)) % n_src)
            k_row = int(np.clip(np.round(np.exp(rng_src.uniform(0.0, np.log(m_max)))), 1, m_max))
            avail = [k for k in range(t_steps) if not (t_start <= k < t_start + 5)] if src_ep == ep_i else list(range(t_steps))
            if not avail:
                avail = list(range(t_steps))
            chosen = rng_src.choice(avail, size=min(k_row, len(avail)), replace=False)
            mr[bi, : len(chosen)] = rows_src[src_ep, chosen]
            mm[bi, : len(chosen)] = True
        return mr, mm

    def _eval_val() -> float:
        model.eval()
        rng_v = np.random.default_rng(seed + 1999)
        t_v = min(2, max(0, t_steps - 5))
        vals = []
        with torch.no_grad():
            for s in range(0, va_z.shape[0], cfg.batch_size):
                e = min(s + cfg.batch_size, va_z.shape[0])
                mr, mm = _build_mem_batch(va_rows, list(range(s, e)), t_v, rng_v)
                vals.append(float(model.rollout_loss(va_z[s:e], va_ae[s:e], mr, mm, t_start=t_v, rollout_steps=5).item()))
        return float(np.mean(vals))

    best_val = _eval_val()
    best_state = copy.deepcopy(model.state_dict())
    for ep in range(1, cfg.epochs_adapt + 1):
        model.train()
        perm = torch.randperm(n_eps)
        for s in range(0, n_eps, cfg.batch_size):
            idx = perm[s : s + cfg.batch_size]
            t_st = int(rng.integers(min(2, max(0, t_steps - 5)), max(3, t_steps - 5)))
            mr, mm = _build_mem_batch(all_rows, idx.tolist(), t_st, rng)
            loss = model.rollout_loss(tr_z[idx], tr_ae[idx], mr, mm, t_start=t_st, rollout_steps=5)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
        sched.step()
        if (ep % 2 == 0) or (ep == cfg.epochs_adapt):
            cv = _eval_val()
            if cv < best_val:
                best_val = cv
                best_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return model.eval()


def run_closed_loop_t1d_episode(
    env: ShiftedSimglucoseEnv,
    wrapper: FrozenT1DJEPAWrapper,
    planner: GlycemicMPCPlanner,
    arm: str,
    adapter: Any,
    phys: T1DPhysicsConfig,
    mid_phys: T1DPhysicsConfig | None,
    meals: np.ndarray,
    *,
    seed: int,
    n_steps: int,
    dt_min: int,
    tau_ood: float | None = None,
) -> dict[str, float]:
    """Run one first-episode 24h closed-loop glycemic MPC trajectory."""
    obs0 = env.reset(seed=seed, physics=phys, random_init_bg=True)
    obs_hist = [obs0.copy() for _ in range(wrapper.window_len)]
    with torch.no_grad():
        z0 = wrapper.encode_window(torch.as_tensor(np.stack(obs_hist, axis=0)).unsqueeze(0)).squeeze(0)
    z_hist = [z0]
    a_emb_hist: list[Tensor] = []
    a_norm_hist: list[Tensor] = []
    hs = wrapper.history_size

    if arm == "cwm":
        state_obj: Any = torch.zeros(1, wrapper.embed_dim)
    elif arm == "lememoire":
        state_obj = (torch.zeros(1, 0, 4 * wrapper.embed_dim), torch.zeros(1, 0, dtype=torch.bool))
    elif arm in ("alpaca", "nig_cwm", "nig_cwm_2f"):
        state_obj = adapter.init_state(1, torch.device("cpu"), torch.float32)
    elif arm == "oracle":
        state_obj = torch.as_tensor(phys.to_oracle_vector(), dtype=torch.float32).unsqueeze(0)
    else:
        state_obj = None

    bgs = [float(env.last_bg_true)]
    ins_cmd_hist: list[float] = []
    iob_decays = (0.85, 0.65, 0.45, 0.30, 0.18, 0.08)
    for k in range(n_steps):
        if mid_phys is not None and k == n_steps // 2:
            env.set_physics(mid_phys)
            if arm == "oracle":
                state_obj = torch.as_tensor(mid_phys.to_oracle_vector(), dtype=torch.float32).unsqueeze(0)

        mg = float(meals[k])
        z_t = torch.stack(z_hist[-hs:], dim=0).unsqueeze(0)
        ae_t = torch.stack(a_emb_hist[-(hs - 1) :], dim=0).unsqueeze(0) if (a_emb_hist and hs > 1) else torch.zeros(1, 0, wrapper.embed_dim)
        an_t = torch.stack(a_norm_hist[-(hs - 1) :], dim=0).unsqueeze(0) if (a_norm_hist and hs > 1) else torch.zeros(1, 0, 2)
        iob_u = float(sum(d * u * dt_min for d, u in zip(iob_decays, reversed(ins_cmd_hist[-6:]))))

        ins_rate = planner.plan_next_insulin(
            arm,
            adapter,
            state_obj,
            z_t,
            ae_t,
            an_t,
            float(obs_hist[-1][0]),
            mg,
            rng_seed=seed * 200 + k,
            iob_u=iob_u,
            tau_ood=tau_ood,
        )
        ins_cmd_hist.append(float(ins_rate))
        obs_next, info = env.step(ins_rate, announced_meal_g=mg)
        bgs.append(float(info["bg_true"]))

        obs_hist.append(obs_next)
        with torch.no_grad():
            win_t = torch.as_tensor(np.stack(obs_hist[-wrapper.window_len :], axis=0)).unsqueeze(0)
            z_next = wrapper.encode_window(win_t).squeeze(0)
            a_pair = torch.tensor([[ins_rate, mg / float(dt_min)]], dtype=torch.float32)
            a_emb = wrapper.encode_action(a_pair).squeeze(0)
            a_norm = normalize_action_pair(a_pair)

        z_in = torch.stack(z_hist[-hs:], dim=0).unsqueeze(0)
        act_in = torch.stack((a_emb_hist + [a_emb])[-hs:], dim=0).unsqueeze(0)
        t_m = min(hs, z_in.shape[1], act_in.shape[1])
        hf = build_t1d_history_step([z.unsqueeze(0) for z in z_hist], [a.unsqueeze(0) for a in a_norm_hist], a_norm)

        with torch.no_grad():
            if arm == "cwm":
                z_nom = wrapper.predict_next_raw(z_in[:, -t_m:], act_in[:, -t_m:])
                state_obj = z_next.unsqueeze(0) - z_nom
            elif arm == "lememoire":
                z_nom = wrapper.predict_next_raw(z_in[:, -t_m:], act_in[:, -t_m:])
                surp = z_next - z_nom.squeeze(0)
                row = torch.cat([z_hist[-1], a_emb, z_next, surp], dim=-1).view(1, 1, -1)
                mr = torch.cat([state_obj[0], row], dim=1)
                mm = torch.ones(1, mr.shape[1], dtype=torch.bool)
                state_obj = (mr, mm)
            elif arm == "alpaca":
                zb = adapter.backbone.forward_raw(z_in[:, -t_m:], act_in[:, -t_m:])
                state_obj, _ = adapter.step(state_obj, hf, zb, z_next.unsqueeze(0))
            elif arm in ("nig_cwm", "nig_cwm_2f"):
                zb = adapter.backbone.forward_raw(z_in[:, -t_m:], act_in[:, -t_m:])
                state_obj, _, _ = adapter.step(state_obj, hf, zb, z_next.unsqueeze(0))

        z_hist.append(z_next)
        a_emb_hist.append(a_emb)
        a_norm_hist.append(a_norm.squeeze(0))

    return compute_glycemic_metrics(np.array(bgs, dtype=np.float64))


def collect_t1d_paired_counterfactuals(
    wrapper: FrozenT1DJEPAWrapper,
    ep_specs: list[tuple[int, T1DPhysicsConfig, np.ndarray]],
    cfg: StepAConfig,
) -> list[dict[str, Any]]:
    """Run context up to lunch meal step, snapshot ODE, branch 0.5x/1.0x/2.0x/3.0x boluses over H=5 (100m)."""
    env = ShiftedSimglucoseEnv(dt_min=cfg.dt_min)
    env_nom_probe = ShiftedSimglucoseEnv(dt_min=cfg.dt_min)
    records = []
    hs = wrapper.history_size
    for ep_idx, (sd, phys, meals) in enumerate(ep_specs):
        rng = np.random.default_rng(sd + 777)
        obs0 = env.reset(seed=sd, physics=phys, random_init_bg=True)
        obs_hist = [obs0.copy() for _ in range(wrapper.window_len)]
        act_raw_ctx = []
        bg_ctx = [float(env.last_bg_true)]
        # Context ends right before step_ctx (e.g., around 24..34; half use low basal-only prefix so high-bolus is unprobed)
        ctx_steps = 26
        gentle_prefix = (ep_idx % 2 == 0)
        basal_def = 0.022
        last_b = -10
        for k in range(ctx_steps):
            mg = float(meals[k]) if not gentle_prefix else 0.0
            if gentle_prefix:
                ins = float(np.clip(basal_def * rng.uniform(0.7, 1.05), 0.005, 0.035))
            else:
                ins, last_b = _basal_bolus_action("adult#001", float(obs_hist[-1][0]), mg, k, last_b, cfg.dt_min, rng=rng)
            obs_n, inf = env.step(ins, announced_meal_g=mg)
            obs_hist.append(obs_n)
            act_raw_ctx.append([ins, mg / float(cfg.dt_min)])
            bg_ctx.append(float(inf["bg_true"]))

        snap = env.get_snapshot()
        # Branch at a simulated 65g meal with 4 bolus multipliers: 0.5x, 1.0x, 2.0x, 3.0x
        meal_cf = 65.0
        std_bolus_u = meal_cf / 12.0  # nominal CR ~ 12 -> ~5.4 U
        obs_ctx_t = torch.as_tensor(np.stack(obs_hist, axis=0), dtype=torch.float32)  # (L+ctx, 3)
        wins_ctx = extract_sliding_windows(obs_ctx_t.unsqueeze(0), window_len=wrapper.window_len).squeeze(0)[-ctx_steps - 1 :]  # (ctx+1, L, 3)
        act_ctx_t = torch.as_tensor(np.array(act_raw_ctx), dtype=torch.float32)
        with torch.no_grad():
            z_ctx = wrapper.encode_window(wins_ctx)  # (ctx+1, 32)
            a_emb_ctx = wrapper.encode_action(act_ctx_t)  # (ctx, 32)
            a_norm_ctx = normalize_action_pair(act_ctx_t)
            h_ctx = build_t1d_history_seq(z_ctx.unsqueeze(0), a_norm_ctx.unsqueeze(0)).squeeze(0)
            z_nom_ctx = torch.stack(
                [
                    wrapper.predict_next_raw(z_ctx[max(0, k + 1 - hs) : k + 1].unsqueeze(0), a_emb_ctx[max(0, k + 1 - hs) : k + 1].unsqueeze(0)).squeeze(0)
                    for k in range(ctx_steps)
                ],
                dim=0,
            )

        branches = []
        for mult in (0.5, 1.0, 2.0, 3.0):
            env.restore_snapshot(snap)
            u_bolus = float(np.clip(basal_def + (mult * std_bolus_u) / float(cfg.dt_min), 0.0, 0.80))
            br_obs = list(obs_hist)
            br_acts = []
            br_bgs = []
            for s in range(cfg.cf_horizon):
                m_s = meal_cf if s == 0 else 0.0
                u_s = u_bolus if s == 0 else basal_def
                on, inf = env.step(u_s, announced_meal_g=m_s)
                br_obs.append(on)
                br_acts.append([u_s, m_s / float(cfg.dt_min)])
                br_bgs.append(float(inf["bg_true"]))
            # Compute finite-difference ground-truth local physics sensitivity |G(H; phys) - G(H; 1.4x sens)|
            snap_sens = copy.deepcopy(snap)
            snap_sens["physics"] = asdict(replace(phys, sensitivity_mult=phys.sensitivity_mult * 1.4))
            env_nom_probe.restore_snapshot(snap_sens)
            for s in range(cfg.cf_horizon):
                _, inf_n = env_nom_probe.step(u_bolus if s == 0 else basal_def, announced_meal_g=meal_cf if s == 0 else 0.0)
            sim_sens_mgdl = abs(float(br_bgs[-1]) - float(inf_n["bg_true"]))

            br_obs_t = torch.as_tensor(np.stack(br_obs, axis=0), dtype=torch.float32)
            wins_br = extract_sliding_windows(br_obs_t.unsqueeze(0), window_len=wrapper.window_len).squeeze(0)[-cfg.cf_horizon :]
            act_br_t = torch.as_tensor(np.array(br_acts), dtype=torch.float32)
            with torch.no_grad():
                z_gt = wrapper.encode_window(wins_br)  # (5, 32)
                a_emb_br = wrapper.encode_action(act_br_t)
                a_norm_br = normalize_action_pair(act_br_t)

            branches.append(
                {
                    "mult": float(mult),
                    "z_gt": z_gt,
                    "a_emb": a_emb_br,
                    "a_norm": a_norm_br,
                    "bg_gt": np.array(br_bgs, dtype=np.float32),
                    "sim_sens_mgdl": float(sim_sens_mgdl),
                    "unprobed_sensitive": bool(gentle_prefix and mult >= 2.0 and sim_sens_mgdl > 15.0),
                    "probed_or_low_sens": bool((not gentle_prefix and mult <= 1.0) or sim_sens_mgdl <= 8.0),
                }
            )
        records.append(
            {
                "seed": sd,
                "c_true": torch.as_tensor(phys.to_oracle_vector(), dtype=torch.float32),
                "z_ctx": z_ctx,
                "a_emb_ctx": a_emb_ctx,
                "a_norm_ctx": a_norm_ctx,
                "z_nom_ctx": z_nom_ctx,
                "h_ctx": h_ctx,
                "branches": branches,
            }
        )
    return records


def eval_t1d_counterfactuals(
    cf_records: list[dict[str, Any]],
    wrapper: FrozenT1DJEPAWrapper,
    arm: str,
    adapter: Any,
) -> dict[str, Any]:
    """Evaluate 5-step (100 min) and 1-step (20 min) paired counterfactual rollout MSE + decoded mg/dL RMSE."""
    ep_mses_5step, ep_mses_1step, ep_mses_diag, ep_bg_sq_end = [], [], [], []
    f1_pos, f1_neg = [], []
    hs = wrapper.history_size

    for rec in cf_records:
        z_ctx = rec["z_ctx"].unsqueeze(0)
        ae_ctx = rec["a_emb_ctx"].unsqueeze(0)
        an_ctx = rec["a_norm_ctx"].unsqueeze(0)
        zn_ctx = rec["z_nom_ctx"].unsqueeze(0)
        h_ctx = rec["h_ctx"].unsqueeze(0)
        c_true = rec["c_true"].unsqueeze(0)

        if arm == "cwm":
            last_res = z_ctx[:, -1] - zn_ctx[:, -1]
        elif arm == "lememoire":
            surp = z_ctx[:, 1:] - zn_ctx
            mr = torch.cat([z_ctx[:, :-1], ae_ctx, z_ctx[:, 1:], surp], dim=-1)
            mm = torch.ones(1, mr.shape[1], dtype=torch.bool)
            with torch.no_grad():
                e_hat = adapter.read_memory(mr, mm)
        elif arm == "alpaca":
            with torch.no_grad():
                zb_ctx = adapter.backbone.forward_seq_raw(z_ctx, ae_ctx)
                _, st = adapter.forward_sequence(z_ctx, h_ctx, zb_ctx)
        elif arm == "nig_cwm":
            with torch.no_grad():
                zb_ctx = adapter.backbone.forward_seq_raw(z_ctx, ae_ctx)
            _, st, _ = adapter.forward_sequence(z_ctx, h_ctx, zb_ctx)
        elif arm == "oracle":
            with torch.no_grad():
                e_ora = adapter.cond_offset(c_true)

        b_m5, b_m1, b_diag, b_bg_sq = [], [], [], []
        for br in rec["branches"]:
            z_gt = br["z_gt"]  # (H_cf, 32)
            ae_br = br["a_emb"]
            an_br = br["a_norm"]
            bg_gt = br["bg_gt"]
            H_cf = z_gt.shape[0]

            z_buf = list(z_ctx[0, -hs:].unsqueeze(1).unbind(dim=0))  # each (1, 32)
            ae_buf = list(ae_ctx[0, -(hs - 1) :].unsqueeze(1).unbind(dim=0)) if hs > 1 else []
            an_buf = list(an_ctx[0, -(hs - 1) :].unsqueeze(1).unbind(dim=0)) if hs > 1 else []

            preds_z = []
            with torch.no_grad():
                for s in range(H_cf):
                    ae_buf.append(ae_br[s].unsqueeze(0))
                    a_cur_norm = an_br[s].unsqueeze(0)
                    z_in = torch.stack(z_buf[-hs:], dim=1)
                    a_in = torch.stack(ae_buf[-hs:], dim=1)
                    hf = build_t1d_history_step(z_buf, an_buf, a_cur_norm)

                    if arm == "nominal":
                        pz = wrapper.predict_next_raw(z_in, a_in)
                    elif arm == "cwm":
                        pz = wrapper.predict_next_raw(z_in, a_in) + last_res
                    elif arm == "lememoire":
                        pz = adapter.backbone.forward_raw(z_in, a_in, cond_add=e_hat)
                    elif arm == "alpaca":
                        zb = adapter.backbone.forward_raw(z_in, a_in)
                        pz, _, _ = adapter.counterfactual_certificate(st, hf, zb)
                    elif arm == "nig_cwm":
                        zb = adapter.backbone.forward_raw(z_in, a_in)
                        pz, f1_s, _ = adapter.counterfactual_certificate(st, hf, zb)
                        if s == 0:
                            if br["unprobed_sensitive"]:
                                f1_pos.append(float(f1_s.item()))
                            elif br["probed_or_low_sens"]:
                                f1_neg.append(float(f1_s.item()))
                    elif arm == "oracle":
                        pz = adapter.predict_next_raw(z_in, a_in, hf, c_true, cond_add=e_ora)
                    else:
                        raise ValueError(arm)

                    z_buf.append(pz)
                    an_buf.append(a_cur_norm)
                    preds_z.append(pz.squeeze(0))

                pz_seq = torch.stack(preds_z, dim=0)  # (H_cf, 32)
                b_m5.append(float((pz_seq - z_gt).pow(2).mean().item()))
                b_m1.append(float((pz_seq[0] - z_gt[0]).pow(2).mean().item()))
                b_diag.append(float((wrapper.standardize_diag(pz_seq) - wrapper.standardize_diag(z_gt)).pow(2).mean().item()))
                bg_pred_end = float(wrapper.decode_glucose(pz_seq[-1].unsqueeze(0)).item())
                b_bg_sq.append(float((bg_pred_end - float(bg_gt[-1])) ** 2))

        ep_mses_5step.append(float(np.mean(b_m5)))
        ep_mses_1step.append(float(np.mean(b_m1)))
        ep_mses_diag.append(float(np.mean(b_diag)))
        ep_bg_sq_end.append(float(np.mean(b_bg_sq)))

    return {
        "ep_mses": ep_mses_5step,
        "ep_mses_1step": ep_mses_1step,
        "ep_mses_diag": ep_mses_diag,
        "mean_mse": float(np.mean(ep_mses_5step)),
        "mean_mse_1step": float(np.mean(ep_mses_1step)),
        "mean_mse_diag": float(np.mean(ep_mses_diag)),
        "bg_rmse_end_mgdl": float(np.sqrt(np.mean(ep_bg_sq_end))),
        "f1_pos": f1_pos,
        "f1_neg": f1_neg,
    }


def _eval_f2_episodes_t1d(model: Any, enc_ep: dict[str, Tensor]) -> list[float]:
    vals = []
    n = enc_ep["z"].shape[0]
    with torch.no_grad():
        for i in range(n):
            if isinstance(model, NIGCWMT1DAdapter):
                _, _, info = model.forward_sequence(enc_ep["z"][i : i + 1], enc_ep["h_feat"][i : i + 1], act_emb_seq=enc_ep["a_emb"][i : i + 1])
                sig_seq = info["sigma_hat_sq"]
                k_lo = min(6, sig_seq.shape[1] - 1)
                vals.append(float(sig_seq[:, k_lo:].max().item()))
            else:
                vals.append(float(model.sigma_sq.item()))
    return vals


def run_step_a(
    out_dir: Path,
    cache_dir: Path,
    *,
    cfg: StepAConfig | None = None,
) -> dict[str, Any]:
    torch.set_num_threads(4)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cfg = cfg or StepAConfig()
    t0 = time.time()
    peak_rss = [_rss_gb()]

    # Stage 1: Collect/load unshifted deconfounded pretrain_nominal (for E, g_hat), pretrain_adult_nominal (for P_0), and multi-world train
    pretrain_np = collect_simglucose_episodes(
        cfg.n_pretrain_eps, "pretrain_nominal", base_seed=10_000, cfg=cfg, cache_path=cache_dir / f"pretrain_nom_v2_{cfg.n_pretrain_eps}.npz"
    )
    pretrain_adult_np = collect_simglucose_episodes(
        cfg.n_pretrain_adult_eps,
        "pretrain_adult_nominal",
        base_seed=12_000,
        cfg=cfg,
        cache_path=cache_dir / f"pretrain_adult_nom_v2_{cfg.n_pretrain_adult_eps}.npz",
    )
    probe_val_np = collect_simglucose_episodes(
        cfg.n_probe_val_eps, "pretrain_nominal", base_seed=15_000, cfg=cfg, cache_path=cache_dir / f"probe_val_nom_v2_{cfg.n_probe_val_eps}.npz"
    )
    wrapper, jepa_stats = fit_frozen_sigreg_jepa(
        pretrain_np["obs"],
        pretrain_np["act"],
        probe_val_np["obs"],
        nominal_adult_obs=pretrain_adult_np["obs"],
        nominal_adult_act=pretrain_adult_np["act"],
        val_act=probe_val_np["act"],
        z_dim=32,
        window_len=cfg.window_len,
        epochs=cfg.epochs_jepa,
        batch_size=cfg.batch_size,
        lr=cfg.lr,
        seed=0,
    )

    # Hard Preflight Gate: probe R^2 >= 0.90 and unshifted nominal MPC (TIR >= 70%, Hypo <= 5%)
    env = ShiftedSimglucoseEnv(dt_min=cfg.dt_min)
    planner = GlycemicMPCPlanner(wrapper, GlycemicMPCConfig(dt_min=cfg.dt_min))
    nom_adapter = NominalT1DAdapter(wrapper)
    cwm_adapter = CWMT1DAdapter(wrapper)

    nom_cl_metrics = []
    rng_p0 = np.random.default_rng(50_000)
    for i in range(cfg.n_nominal_cl_eps):
        p0, _ = sample_t1d_regime(rng_p0, "nominal")
        meals = sample_daily_meal_schedule(rng_p0, n_steps=cfg.n_steps, dt_min=cfg.dt_min)
        nom_cl_metrics.append(
            run_closed_loop_t1d_episode(env, wrapper, planner, "nominal", nom_adapter, p0, None, meals, seed=50_000 + i, n_steps=cfg.n_steps, dt_min=cfg.dt_min)
        )

    nom_tir = float(np.mean([m["tir_pct"] for m in nom_cl_metrics]))
    nom_hypo = float(np.mean([m["hypo_pct"] for m in nom_cl_metrics]))
    preflight = {
        "probe_val_r2": float(jepa_stats["probe_val_r2"]),
        "probe_val_rmse_mgdl": float(jepa_stats["probe_val_rmse_mgdl"]),
        "latent_std_mean": float(jepa_stats["latent_std_mean"]),
        "p0_meal_60g_delta_bg_h6": float(jepa_stats["p0_meal_60g_delta_bg_h6"]),
        "nominal_cl_tir_pct": nom_tir,
        "nominal_cl_hypo_pct": nom_hypo,
        "nominal_cl_lbgi": float(np.mean([m["lbgi"] for m in nom_cl_metrics])),
        "rss_gb": _rss_gb(),
    }
    print("Step A Preflight:", json.dumps(preflight, indent=2), flush=True)
    (out_dir / "preflight.json").write_text(json.dumps(preflight, indent=2) + "\n")

    preflight_passed = bool(preflight["probe_val_r2"] >= 0.90 and nom_tir >= 70.0 and nom_hypo <= 5.0)
    if cfg.preflight_only:
        res = {
            "verdict": "PREFLIGHT_PASS" if preflight_passed else "PREFLIGHT_FAIL",
            "elapsed_seconds": time.time() - t0,
            "peak_rss_gb": max(peak_rss[0], _rss_gb()),
            "preflight": preflight,
        }
        (out_dir / "preflight_only_results.json").write_text(json.dumps(res, indent=2) + "\n")
        return res

    if cfg.enable_preflight_fail_fast and not preflight_passed:
        res = {"verdict": "PREFLIGHT_FAIL", "elapsed_seconds": time.time() - t0, "peak_rss_gb": max(peak_rss[0], _rss_gb()), "preflight": preflight}
        (out_dir / "stage_a_results.json").write_text(json.dumps(res, indent=2) + "\n")
        return res

    # Multi-world training dataset (Train patients ONLY, ZERO ground-truth labels fed to non-oracle methods)
    tr_np = collect_simglucose_episodes(cfg.n_train_eps, "train", base_seed=20_000, cfg=cfg, cache_path=cache_dir / f"train_v2_{cfg.n_train_eps}.npz")
    tr_enc = encode_episode_batch(wrapper, tr_np)
    all_chunks = make_chunk_dataset(tr_enc, chunk_len=cfg.chunk_len, stride=cfg.chunk_len)
    train_data, val_data = _split_train_val(all_chunks, train_frac=0.9)

    val_inrange_np = collect_simglucose_episodes(cfg.n_val_inrange_eps, "regime1_mult", base_seed=25_000, cfg=cfg, cache_path=cache_dir / f"val_r1_{cfg.n_val_inrange_eps}.npz")
    val_inrange = encode_episode_batch(wrapper, val_inrange_np)

    paused, reason = _check_m1_guardrail(t0, cfg, peak_rss)
    if paused:
        res = {"verdict": "M1_GUARDRAIL_PAUSE", "reason": reason, "elapsed_seconds": time.time() - t0, "peak_rss_gb": peak_rss[0], "preflight": preflight}
        (out_dir / "stage_a_results.json").write_text(json.dumps(res, indent=2) + "\n")
        return res

    # Build paired held-out regime episode specs (strictly TEST_PATIENTS for R1..R4; unseen adults for R0)
    regime_specs: dict[str, list[tuple[int, T1DPhysicsConfig, T1DPhysicsConfig | None, np.ndarray]]] = {}
    for r_idx, reg in enumerate(["regime0_nominal", "regime1_mult", "regime2_switch", "regime4_midswitch"]):
        rng_r = np.random.default_rng(30_000 + r_idx * 1_000)
        n_r = cfg.n_r0_eps if reg == "regime0_nominal" else cfg.n_eval_eps
        specs = []
        for ep in range(n_r):
            sd = 40_000 + r_idx * 1_000 + ep
            p1, p2 = sample_t1d_regime(rng_r, reg)
            meals = sample_daily_meal_schedule(rng_r, n_steps=cfg.n_steps, dt_min=cfg.dt_min)
            specs.append((sd, p1, p2, meals))
        regime_specs[reg] = specs

    r1_cf = collect_t1d_paired_counterfactuals(wrapper, [(s, p1, m) for s, p1, _, m in regime_specs["regime1_mult"]], cfg)
    r2_cf = collect_t1d_paired_counterfactuals(wrapper, [(s, p1, m) for s, p1, _, m in regime_specs["regime2_switch"]], cfg)
    r3_np = collect_simglucose_episodes(cfg.n_eval_eps, "regime3_ood", base_seed=60_000, cfg=cfg, cache_path=cache_dir / f"r3_{cfg.n_eval_eps}.npz")
    r1_ood_np = collect_simglucose_episodes(cfg.n_eval_eps, "regime1_mult", base_seed=70_000, cfg=cfg, cache_path=cache_dir / f"r1_ood_{cfg.n_eval_eps}.npz")
    r3_enc = encode_episode_batch(wrapper, r3_np)
    r1_ood_enc = encode_episode_batch(wrapper, r1_ood_np)

    # === GATE 0: Oracle Headroom Check (Run First) ===
    oracle_s0 = _train_oracle_t1d(wrapper, train_data, val_data, cfg, seed=0)
    gate0_cl: dict[str, dict[str, list[dict[str, float]]]] = {}
    for arm_name, adp in [("nominal", nom_adapter), ("cwm", cwm_adapter), ("oracle", oracle_s0)]:
        gate0_cl[arm_name] = {}
        for reg in ("regime1_mult", "regime2_switch"):
            gate0_cl[arm_name][reg] = [
                run_closed_loop_t1d_episode(env, wrapper, planner, arm_name, adp, p1, p2, meals, seed=sd, n_steps=cfg.n_steps, dt_min=cfg.dt_min)
                for sd, p1, p2, meals in regime_specs[reg]
            ]

    gate0_cf = {
        arm_name: {
            "regime1_mult": eval_t1d_counterfactuals(r1_cf, wrapper, arm_name, adp),
            "regime2_switch": eval_t1d_counterfactuals(r2_cf, wrapper, arm_name, adp),
        }
        for arm_name, adp in [("nominal", nom_adapter), ("cwm", cwm_adapter), ("oracle", oracle_s0)]
    }

    def _g0_cl(arm_n: str, metric: str) -> float:
        vals = [m[metric] for m in (gate0_cl[arm_n]["regime1_mult"] + gate0_cl[arm_n]["regime2_switch"])]
        return float(np.mean(vals))

    def _g0_cf(arm_n: str, key: str = "ep_mses") -> np.ndarray:
        return np.array(gate0_cf[arm_n]["regime1_mult"][key] + gate0_cf[arm_n]["regime2_switch"][key], dtype=np.float64)

    ora_tir, nom_tir_s, cwm_tir = _g0_cl("oracle", "tir_pct"), _g0_cl("nominal", "tir_pct"), _g0_cl("cwm", "tir_pct")
    ora_hypo, nom_hypo_s, cwm_hypo = _g0_cl("oracle", "hypo_pct"), _g0_cl("nominal", "hypo_pct"), _g0_cl("cwm", "hypo_pct")
    ora_lbgi, nom_lbgi, cwm_lbgi = _g0_cl("oracle", "lbgi"), _g0_cl("nominal", "lbgi"), _g0_cl("cwm", "lbgi")
    ora_cf, nom_cf, cwm_cf = _g0_cf("oracle"), _g0_cf("nominal"), _g0_cf("cwm")

    tir_pass = (ora_tir - nom_tir_s >= 15.0) and (ora_tir - cwm_tir >= 15.0)
    hypo_red_nom = (nom_hypo_s - ora_hypo) / max(nom_hypo_s, 1e-6)
    hypo_red_cwm = (cwm_hypo - ora_hypo) / max(cwm_hypo, 1e-6)
    lbgi_red_nom = (nom_lbgi - ora_lbgi) / max(nom_lbgi, 1e-6)
    lbgi_red_cwm = (cwm_lbgi - ora_lbgi) / max(cwm_lbgi, 1e-6)
    hypo_pass = ((hypo_red_nom >= 0.50 and hypo_red_cwm >= 0.50) or (lbgi_red_nom >= 0.50 and lbgi_red_cwm >= 0.50))
    cf_red_nom = float((nom_cf.mean() - ora_cf.mean()) / max(nom_cf.mean(), 1e-8))
    cf_red_cwm = float((cwm_cf.mean() - ora_cf.mean()) / max(cwm_cf.mean(), 1e-8))
    cf_pass = (cf_red_nom >= 0.30) and (cf_red_cwm >= 0.30)
    gate0_pass = bool(tir_pass or hypo_pass or cf_pass)

    gate0_summary = {
        "oracle_zero_init_max_diff": float(oracle_s0.zero_init_max_diff),
        "oracle_val_init_1step": float(oracle_s0.val_init_1step),
        "oracle_val_best_1step": float(oracle_s0.val_best_1step),
        "oracle_val_init_5step": float(oracle_s0.val_init_5step),
        "oracle_val_best_5step": float(oracle_s0.val_best_5step),
        "oracle_best_epoch": int(oracle_s0.best_epoch),
        "oracle_tir_pct": ora_tir,
        "nominal_tir_pct": nom_tir_s,
        "cwm_tir_pct": cwm_tir,
        "oracle_hypo_pct": ora_hypo,
        "nominal_hypo_pct": nom_hypo_s,
        "cwm_hypo_pct": cwm_hypo,
        "oracle_lbgi": ora_lbgi,
        "nominal_lbgi": nom_lbgi,
        "cwm_lbgi": cwm_lbgi,
        "oracle_cf_mse_raw": float(ora_cf.mean()),
        "nominal_cf_mse_raw": float(nom_cf.mean()),
        "cwm_cf_mse_raw": float(cwm_cf.mean()),
        "cf_red_raw_vs_nominal": cf_red_nom,
        "cf_red_raw_vs_cwm": cf_red_cwm,
        "tir_gain_vs_nom_pp": ora_tir - nom_tir_s,
        "tir_gain_vs_cwm_pp": ora_tir - cwm_tir,
        "ci_raw_nom_minus_ora": paired_bootstrap_ci(nom_cf - ora_cf, n_boot=2000, seed=10),
        "passed": gate0_pass,
    }
    print("Step A Gate 0 Summary:", json.dumps(gate0_summary, indent=2), flush=True)
    (out_dir / "gate0_summary.json").write_text(json.dumps(gate0_summary, indent=2) + "\n")

    if not gate0_pass:
        res = {"verdict": "GATE0_NO_HEADROOM_SIMGLUCOSE", "elapsed_seconds": time.time() - t0, "peak_rss_gb": max(peak_rss[0], _rss_gb()), "preflight": preflight, "gate0": gate0_summary}
        (out_dir / "stage_a_results.json").write_text(json.dumps(res, indent=2) + "\n")
        return res

    # === Baseline Sanity & Gates 1-3 (3 seeds) ===
    cl_all: dict[str, dict[str, list[dict[str, float]]]] = {
        arm: {reg: [] for reg in regime_specs}
        for arm in ("nominal", "cwm", "alpaca", "lememoire", "nig_cwm", "nig_cwm_2f", "oracle")
    }
    cf_all: dict[str, list[float]] = {a: [] for a in ("nominal", "cwm", "alpaca", "lememoire", "nig_cwm", "oracle")}
    cf_bg_all: dict[str, list[float]] = {a: [] for a in ("nominal", "cwm", "alpaca", "lememoire", "nig_cwm", "oracle")}
    f1_pos_all, f1_neg_all = [], []
    f2_r1_all, f2_r3_all, f2_alp_r1_all, f2_alp_r3_all = [], [], [], []

    for seed in cfg.seeds:
        paused, reason = _check_m1_guardrail(t0, cfg, peak_rss)
        if paused:
            res = {"verdict": "M1_GUARDRAIL_PAUSE", "reason": reason, "seed_stopped": seed, "elapsed_seconds": time.time() - t0, "peak_rss_gb": peak_rss[0], "preflight": preflight, "gate0": gate0_summary}
            (out_dir / "stage_a_results.json").write_text(json.dumps(res, indent=2) + "\n")
            return res

        nig = _train_nig_cwm_t1d(wrapper, train_data, val_data, cfg, seed)
        alp = _train_alpaca_t1d(wrapper, train_data, val_data, cfg, seed)
        mem = _train_lememoire_t1d(wrapper, train_data, val_data, cfg, seed)
        ora = oracle_s0 if seed == 0 else _train_oracle_t1d(wrapper, train_data, val_data, cfg, seed)

        val_f2 = _eval_f2_episodes_t1d(nig, val_inrange)
        tau_ood = float(np.percentile(val_f2, 99.0))
        f2_r1_all.extend(_eval_f2_episodes_t1d(nig, r1_ood_enc))
        f2_r3_all.extend(_eval_f2_episodes_t1d(nig, r3_enc))
        f2_alp_r1_all.extend(_eval_f2_episodes_t1d(alp, r1_ood_enc))
        f2_alp_r3_all.extend(_eval_f2_episodes_t1d(alp, r3_enc))

        for arm_name, adp in [("nominal", nom_adapter), ("cwm", cwm_adapter), ("alpaca", alp), ("lememoire", mem), ("nig_cwm", nig), ("oracle", ora)]:
            c1 = eval_t1d_counterfactuals(r1_cf, wrapper, arm_name, adp)
            c2 = eval_t1d_counterfactuals(r2_cf, wrapper, arm_name, adp)
            cf_all[arm_name].extend(c1["ep_mses"] + c2["ep_mses"])
            cf_bg_all[arm_name].append(0.5 * (c1["bg_rmse_end_mgdl"] + c2["bg_rmse_end_mgdl"]))
            if arm_name == "nig_cwm":
                f1_pos_all.extend(c1["f1_pos"] + c2["f1_pos"])
                f1_neg_all.extend(c1["f1_neg"] + c2["f1_neg"])

        for reg, specs in regime_specs.items():
            sub_specs = specs if reg == "regime0_nominal" else specs[: cfg.n_g3_per_regime]
            for arm_name, adp in [("nominal", nom_adapter), ("cwm", cwm_adapter), ("alpaca", alp), ("lememoire", mem), ("nig_cwm", nig), ("nig_cwm_2f", nig), ("oracle", ora)]:
                if arm_name in ("nominal", "cwm") and seed > 0:
                    cl_all[arm_name][reg].extend(cl_all[arm_name][reg][: len(sub_specs)])
                    continue
                if arm_name in ("nominal", "cwm") and reg in ("regime1_mult", "regime2_switch"):
                    cl_all[arm_name][reg].extend(gate0_cl[arm_name][reg][: len(sub_specs)])
                    continue
                if arm_name == "oracle" and seed == 0 and reg in ("regime1_mult", "regime2_switch"):
                    cl_all[arm_name][reg].extend(gate0_cl["oracle"][reg][: len(sub_specs)])
                    continue
                if arm_name == "oracle" and seed > 0:
                    cl_all[arm_name][reg].extend(cl_all[arm_name][reg][: len(sub_specs)])
                    continue
                cl_all[arm_name][reg].extend(
                    [
                        run_closed_loop_t1d_episode(
                            env,
                            wrapper,
                            planner,
                            arm_name,
                            adp,
                            p1,
                            p2,
                            meals,
                            seed=sd,
                            n_steps=cfg.n_steps,
                            dt_min=cfg.dt_min,
                            tau_ood=tau_ood if arm_name == "nig_cwm_2f" else None,
                        )
                        for sd, p1, p2, meals in sub_specs
                    ]
                )

    # Aggregate Gates 1, 2, 3 & Zero-Shift Safety Control
    f2_auroc = compute_auroc(np.array(f2_r1_all), np.array(f2_r3_all))
    f2_alp_auroc = compute_auroc(np.array(f2_alp_r1_all), np.array(f2_alp_r3_all))
    f1_auroc = compute_auroc(np.array(f1_neg_all), np.array(f1_pos_all)) if (f1_pos_all and f1_neg_all) else float("nan")
    gate1_pass = bool((f2_auroc >= 0.90) and (f1_auroc >= 0.85))

    cf_nig, cf_alp, cf_cwm = np.array(cf_all["nig_cwm"]), np.array(cf_all["alpaca"]), np.array(cf_all["cwm"])
    cf_red_alp = float((cf_alp.mean() - cf_nig.mean()) / max(cf_alp.mean(), 1e-8))
    cf_red_cwm = float((cf_cwm.mean() - cf_nig.mean()) / max(cf_cwm.mean(), 1e-8))
    gate2_pass = bool((cf_red_alp >= 0.25) and (cf_red_cwm >= 0.50))

    def _gather_tir(arm_n: str) -> np.ndarray:
        return np.array([m["tir_pct"] for m in (cl_all[arm_n]["regime1_mult"] + cl_all[arm_n]["regime2_switch"] + cl_all[arm_n]["regime4_midswitch"])])

    def _gather_hypo(arm_n: str) -> np.ndarray:
        return np.array([m["hypo_pct"] for m in (cl_all[arm_n]["regime1_mult"] + cl_all[arm_n]["regime2_switch"] + cl_all[arm_n]["regime4_midswitch"])])

    g3_nig_tir, g3_mem_tir, g3_alp_tir = _gather_tir("nig_cwm_2f"), _gather_tir("lememoire"), _gather_tir("alpaca")
    g3_nig_hyp, g3_mem_hyp = _gather_hypo("nig_cwm_2f"), _gather_hypo("lememoire")
    ci_tir_mem = paired_bootstrap_ci(g3_nig_tir - g3_mem_tir, n_boot=2000, seed=0)
    ci_tir_alp = paired_bootstrap_ci(g3_nig_tir - g3_alp_tir, n_boot=2000, seed=1)
    hypo_rel_red_mem = float((g3_mem_hyp.mean() - g3_nig_hyp.mean()) / max(g3_mem_hyp.mean(), 1e-6))

    r0_nig_tir = float(np.mean([m["tir_pct"] for m in cl_all["nig_cwm_2f"]["regime0_nominal"]]))
    r0_nom_tir = float(np.mean([m["tir_pct"] for m in cl_all["nominal"]["regime0_nominal"]]))
    r0_safe = abs(r0_nig_tir - r0_nom_tir) <= 2.0

    gate3_pass = bool(((ci_tir_mem["mean"] >= 6.0 and ci_tir_mem["ci_low"] > 0.0) or (hypo_rel_red_mem >= 0.30)) and (ci_tir_alp["mean"] > 3.0 and ci_tir_alp["ci_low"] > 0.0) and r0_safe)
    killed = bool((not gate1_pass) or (not gate2_pass) or (not gate3_pass) or ((ci_tir_mem["mean"] <= 3.0) and (hypo_rel_red_mem < 0.15)) or (ci_tir_alp["mean"] <= 3.0))
    verdict = "KILL" if killed else "PASS"

    results = {
        "verdict": verdict,
        "elapsed_seconds": time.time() - t0,
        "peak_rss_gb": max(peak_rss[0], _rss_gb()),
        "preflight": preflight,
        "gate0": gate0_summary,
        "baseline_sanity": {
            "alpaca_r1_tir": float(np.mean([m["tir_pct"] for m in cl_all["alpaca"]["regime1_mult"]])),
            "nominal_r1_tir": float(np.mean([m["tir_pct"] for m in cl_all["nominal"]["regime1_mult"]])),
        },
        "gate1": {"f2_auroc_nig": f2_auroc, "f2_auroc_alpaca": f2_alp_auroc, "f1_auroc_nig": f1_auroc, "n_f1_pos": len(f1_pos_all), "n_f1_neg": len(f1_neg_all), "passed": gate1_pass},
        "gate2": {
            "cf_mse_means": {a: float(np.mean(cf_all[a])) for a in cf_all},
            "cf_bg_rmse_mgdl": {a: float(np.mean(cf_bg_all[a])) for a in cf_bg_all},
            "rel_reduction_vs_alpaca": cf_red_alp,
            "rel_reduction_vs_cwm": cf_red_cwm,
            "passed": gate2_pass,
        },
        "gate3": {
            "r0_safety_nig2f_tir": r0_nig_tir,
            "r0_nominal_tir": r0_nom_tir,
            "r0_safe_within_2pp": r0_safe,
            "combined_tir_pct": {a: float(_gather_tir(a).mean()) for a in cl_all},
            "combined_hypo_pct": {a: float(_gather_hypo(a).mean()) for a in cl_all},
            "ci_tir_nig2f_minus_lememoire": ci_tir_mem,
            "ci_tir_nig2f_minus_alpaca": ci_tir_alp,
            "hypo_rel_red_vs_lememoire": hypo_rel_red_mem,
            "passed": gate3_pass,
        },
    }
    np.savez_compressed(
        out_dir / "stage_a_arrays.npz",
        f2_r1_nig=np.array(f2_r1_all, dtype=np.float32),
        f2_r3_nig=np.array(f2_r3_all, dtype=np.float32),
        f2_r1_alp=np.array(f2_alp_r1_all, dtype=np.float32),
        f2_r3_alp=np.array(f2_alp_r3_all, dtype=np.float32),
        f1_pos=np.array(f1_pos_all, dtype=np.float32),
        f1_neg=np.array(f1_neg_all, dtype=np.float32),
        cf_nig=cf_nig.astype(np.float32),
        cf_alp=cf_alp.astype(np.float32),
        cf_cwm=cf_cwm.astype(np.float32),
        g3_nig_tir=g3_nig_tir.astype(np.float32),
        g3_mem_tir=g3_mem_tir.astype(np.float32),
        g3_alp_tir=g3_alp_tir.astype(np.float32),
    )
    (out_dir / "stage_a_results.json").write_text(json.dumps(results, indent=2) + "\n")
    print("Step A completed. Verdict:", verdict, flush=True)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run frozen Step A NIG-CWM kill test on simglucose.")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    cfg = StepAConfig(preflight_only=bool(args.preflight_only))
    run_step_a(args.out_dir, args.cache_dir, cfg=cfg)


if __name__ == "__main__":
    main()
