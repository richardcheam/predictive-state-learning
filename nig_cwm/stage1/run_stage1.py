"""Stage 1 frozen LeWM PushT kill-test runner (Gates 0-3 + Hard Kill Rule)."""

from __future__ import annotations

import argparse
import copy
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import h5py

try:
    import hdf5plugin  # noqa: F401
except ImportError:
    pass
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import zstandard
from torch import Tensor

from nig_cwm.synthetic_witness import compute_auroc, paired_bootstrap_ci
from nig_cwm.whitening import LatentPreWhitener
from nig_cwm.stage1.cem_planner import CEMConfig, UnifiedCEMPlanner
from nig_cwm.stage1.lewm_loader import (
    LEWM_WEIGHTS_SHA256,
    PUSHT_H5_ZST_SHA256,
    FrozenLeWMWrapper,
    load_frozen_lewm,
    sha256_file,
    verify_sha256,
)
from nig_cwm.stage1.models import (
    ALPaCAJEPAAdapter,
    CWMAdapter,
    LeMemoireAdapter,
    NIGCWMJEPAAdapter,
    NominalLeWMAdapter,
    OracleJEPAAdapter,
    build_history_features_seq,
    build_history_features_step,
)
from nig_cwm.stage1.pusht_shifted import PhysicsConfig, ShiftedPushTEnv, sample_physics


@dataclass
class Stage1Config:
    n_whitener_eps: int = 120
    n_nominal_val_eps: int = 20
    n_nominal_cl_eps: int = 20
    n_train_eps: int = 1200
    n_val_inrange_eps: int = 50
    n_eval_eps: int = 50
    train_blocks: int = 15
    eval_blocks: int = 10
    cf_context_blocks: int = 6
    action_block: int = 5
    receding_horizon: int = 5
    r: int = 8
    beta: float = 0.95
    epochs: int = 40
    batch_size: int = 64
    lr: float = 1e-3
    lr_backbone: float = 1e-4
    weight_decay: float = 1e-2
    grad_clip: float = 1.0
    seeds: tuple[int, ...] = (0, 1, 2)
    enable_preflight_fail_fast: bool = True


def decompress_h5_zst(zst_path: Path, h5_path: Path) -> Path:
    verify_sha256(zst_path, PUSHT_H5_ZST_SHA256)
    if h5_path.is_file() and h5_path.stat().st_size > 0:
        return h5_path
    tmp = h5_path.with_suffix(".h5.part")
    dctx = zstandard.ZstdDecompressor()
    with zst_path.open("rb") as src, tmp.open("wb") as dst:
        dctx.copy_stream(src, dst)
    tmp.replace(h5_path)
    return h5_path


def _to_hwc_224_float(arr: np.ndarray) -> np.ndarray:
    t = torch.as_tensor(arr)
    if t.ndim == 3 and t.shape[0] == 3 and t.shape[-1] != 3:
        t = t.permute(1, 2, 0)
    t = t.float()
    if float(t.max()) <= 1.0:
        t = t * 255.0
    if t.shape[:2] != (224, 224):
        t = torch.nn.functional.interpolate(
            t.permute(2, 0, 1).unsqueeze(0), size=(224, 224), mode="bilinear", align_corners=False
        )[0].permute(1, 2, 0)
    return t.cpu().numpy()


def fit_whitener_and_verify_nominal(
    lewm_model: torch.nn.Module,
    h5_path: Path,
    cfg: Stage1Config,
    device: torch.device,
) -> tuple[FrozenLeWMWrapper, dict[str, Any], list[tuple[np.ndarray, np.ndarray]]]:
    """Fit action scaler + ZCA whitener on nominal H5, build disjoint reachable-goal pool, and verify P_0 + CEM parity."""
    with h5py.File(h5_path, "r", swmr=True) as f:
        ep_len = f["ep_len"][:]
        ep_off = f["ep_offset"][:]
        actions_all = f["action"][:]
        valid_mask = ~np.isnan(actions_all).any(axis=1)
        act_mean = actions_all[valid_mask].mean(axis=0).astype(np.float32)
        act_std = actions_all[valid_mask].std(axis=0).astype(np.float32)

        tmp_whitener = LatentPreWhitener(dim=192, relative_eps=0.05).to(device)
        tmp_wrap = FrozenLeWMWrapper(lewm_model, tmp_whitener, act_mean, act_std, action_block=cfg.action_block).to(device)

        # Encode nominal training episodes strictly for pre-whitening
        n_fit = min(cfg.n_whitener_eps, len(ep_len) - cfg.n_nominal_val_eps)
        nominal_embs = []
        for ep in range(n_fit):
            s, l = int(ep_off[ep]), int(ep_len[ep])
            idx = np.arange(s, s + l, cfg.action_block)
            pix = f["pixels"][idx]
            for b0 in range(0, len(pix), 64):
                nominal_embs.append(tmp_wrap.encode_rgb(pix[b0 : b0 + 64]).cpu())
        all_nom_emb = torch.cat(nominal_embs, dim=0)
        tmp_whitener.fit(all_nom_emb.to(device))

        # Verify nominal 1-step & 5-step P_0 prediction MSE (raw, diag_std, and whitened) on held-out nominal H5 episodes
        err_1step, err_5step = [], []
        err_1step_diag, err_5step_diag = [], []
        err_1step_raw, err_5step_raw = [], []
        has_state = "state" in f
        replay_records: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        h5_pix_shape: list[int] | None = None
        for ep in range(n_fit, min(len(ep_len), n_fit + max(cfg.n_nominal_val_eps, cfg.n_nominal_cl_eps))):
            s, l = int(ep_off[ep]), int(ep_len[ep])
            if has_state and len(replay_records) < cfg.n_nominal_cl_eps and l >= (5 * cfg.action_block + 1):
                st_init = np.asarray(f["state"][s], dtype=np.float64)
                st_goal = np.asarray(f["state"][s + 5 * cfg.action_block], dtype=np.float64)
                pix_init = np.asarray(f["pixels"][s])
                pix_goal = np.asarray(f["pixels"][s + 5 * cfg.action_block])
                gt_acts = np.asarray(f["action"][s : s + 5 * cfg.action_block], dtype=np.float32).reshape(
                    5, cfg.action_block, 2
                )
                if h5_pix_shape is None:
                    h5_pix_shape = list(pix_init.shape)
                replay_records.append((st_init, st_goal, pix_init, pix_goal, gt_acts))
            if ep >= n_fit + cfg.n_nominal_val_eps:
                continue
            n_blk = (l - 1) // cfg.action_block
            if n_blk < 8:
                continue
            frame_idx = s + np.arange(n_blk + 1) * cfg.action_block
            raw_ep = tmp_wrap.encode_rgb(f["pixels"][frame_idx])  # (n_blk+1, 192)
            act_seq = torch.as_tensor(
                f["action"][s : s + n_blk * cfg.action_block].reshape(n_blk, cfg.action_block, 2),
                dtype=torch.float32,
                device=device,
            )
            act_emb = tmp_wrap.encode_action_block(act_seq)
            z_ep = tmp_wrap.whiten(raw_ep)
            d_ep = tmp_wrap.standardize_diag(raw_ep)
            # Evaluate 1-step and 5-step rollout from t=2
            hs = tmp_wrap.history_size
            t0 = 2
            buf = [raw_ep[i] for i in range(t0 + 1)]
            for k in range(5):
                t = t0 + k
                raw_h = torch.stack(buf[-hs:], dim=0).unsqueeze(0)
                act_h = act_emb[max(0, t + 1 - hs) : t + 1].unsqueeze(0)
                pred_raw = tmp_wrap.predict_next_raw(raw_h, act_h).squeeze(0)
                buf.append(pred_raw)
                if k == 0:
                    err_1step.append(float((tmp_wrap.whiten(pred_raw) - z_ep[t + 1]).pow(2).mean()))
                    err_1step_diag.append(float((tmp_wrap.standardize_diag(pred_raw) - d_ep[t + 1]).pow(2).mean()))
                    err_1step_raw.append(float((pred_raw - raw_ep[t + 1]).pow(2).mean()))
                if k == 4:
                    err_5step.append(float((tmp_wrap.whiten(pred_raw) - z_ep[t + 1]).pow(2).mean()))
                    err_5step_diag.append(float((tmp_wrap.standardize_diag(pred_raw) - d_ep[t + 1]).pow(2).mean()))
                    err_5step_raw.append(float((pred_raw - raw_ep[t + 1]).pow(2).mean()))

        # Disjoint held-out H5 trajectory starts + 5-block expert action snippets for reachable PushT start-goal pairs
        h5_goal_pool: list[tuple[np.ndarray, np.ndarray]] = []
        pool_start = n_fit + cfg.n_nominal_val_eps
        if has_state:
            for ep in range(pool_start, min(len(ep_len), pool_start + 250)):
                s, l = int(ep_off[ep]), int(ep_len[ep])
                if l < (5 * cfg.action_block + 1):
                    continue
                st_init = np.asarray(f["state"][s], dtype=np.float64)
                gt_acts = np.asarray(f["action"][s : s + 5 * cfg.action_block], dtype=np.float32).reshape(
                    5, cfg.action_block, 2
                )
                h5_goal_pool.append((st_init, gt_acts))

    def _fit_state_dim(st: np.ndarray, env_dim: int) -> np.ndarray:
        if len(st) == env_dim:
            return st
        if len(st) > env_dim:
            return st[:env_dim]
        out = np.zeros(env_dim, dtype=np.float64)
        out[: len(st)] = st
        return out

    # Auto-detect with_target render parity against H5 frames
    matched_with_target = True
    l1_wt_true: float | None = None
    l1_wt_false: float | None = None
    emb_mse_init: float | None = None
    emb_mse_goal: float | None = None
    gt_replay_succ: float | None = None
    gt_replay_pos_err: float | None = None
    gt_replay_ang_err: float | None = None
    sim_1step_raw: list[float] = []
    sim_5step_raw: list[float] = []

    if replay_records:
        env_t = ShiftedPushTEnv(action_block=cfg.action_block, with_target=True)
        env_f = ShiftedPushTEnv(action_block=cfg.action_block, with_target=False)
        probe_info, _ = env_t.reset(seed=51_000, physics=PhysicsConfig())
        env_dim = len(probe_info["obs"]["state"])
        st_i0, st_g0, pix_i0, _, _ = replay_records[0]
        _, rgb_t0 = env_t.reset(seed=51_000, physics=PhysicsConfig(), state=_fit_state_dim(st_i0, env_dim), goal_state=_fit_state_dim(st_g0, env_dim))
        _, rgb_f0 = env_f.reset(seed=51_000, physics=PhysicsConfig(), state=_fit_state_dim(st_i0, env_dim), goal_state=_fit_state_dim(st_g0, env_dim))
        h5_hwc = _to_hwc_224_float(pix_i0)
        l1_wt_true = float(np.abs(_to_hwc_224_float(rgb_t0) - h5_hwc).mean())
        l1_wt_false = float(np.abs(_to_hwc_224_float(rgb_f0) - h5_hwc).mean())
        matched_with_target = bool(l1_wt_true <= l1_wt_false)
        if matched_with_target:
            env_f.close()
            env = env_t
        else:
            env_t.close()
            env = env_f

        # Verify embedding parity & H5 ground-truth action replay physics parity + simulator P_0 rollout
        init_emb_mses, goal_emb_mses = [], []
        gt_succs, gt_pos_errs, gt_ang_errs = [], [], []
        for idx_r, (r_init, r_goal, pix_i, pix_g, gt_acts) in enumerate(replay_records):
            st_i_fit = _fit_state_dim(r_init, env_dim)
            st_g_fit = _fit_state_dim(r_goal, env_dim)
            info_r, rgb_r0 = env.reset(seed=52_000 + idx_r, physics=PhysicsConfig(), state=st_i_fit, goal_state=st_g_fit)
            raw_h5_i = tmp_wrap.encode_rgb(pix_i).squeeze(0)
            raw_sim_i = tmp_wrap.encode_rgb(rgb_r0).squeeze(0)
            raw_h5_g = tmp_wrap.encode_rgb(pix_g).squeeze(0)
            raw_sim_g = tmp_wrap.encode_rgb(info_r["goal_rgb"]).squeeze(0)
            init_emb_mses.append(float((raw_h5_i - raw_sim_i).pow(2).mean()))
            goal_emb_mses.append(float((raw_h5_g - raw_sim_g).pow(2).mean()))

            sim_frames = [raw_sim_i]
            obs_end = info_r["obs"]
            any_gt_succ = False
            for b in range(gt_acts.shape[0]):
                obs_end, rgb_rb, succ_step, _ = env.step_block(gt_acts[b])
                any_gt_succ = any_gt_succ or bool(succ_step)
                sim_frames.append(tmp_wrap.encode_rgb(rgb_rb).squeeze(0))
            cur_s = obs_end["state"]
            goal_s = env.env.goal_state
            pos_err = float(np.linalg.norm(goal_s[:4] - cur_s[:4]))
            ang_diff = abs(float(goal_s[4] - cur_s[4])) % (2.0 * np.pi)
            ang_err = min(ang_diff, 2.0 * np.pi - ang_diff)
            gt_succs.append(float(any_gt_succ or env.env.eval_state(goal_s, cur_s)[0]))
            gt_pos_errs.append(pos_err)
            gt_ang_errs.append(ang_err)

            sim_seq = torch.stack(sim_frames, dim=0)  # (6, 192)
            act_emb_gt = tmp_wrap.encode_action_block(torch.as_tensor(gt_acts, dtype=torch.float32, device=device))
            hs = tmp_wrap.history_size
            buf_s = [sim_seq[0]]
            for k in range(5):
                raw_h = torch.stack(buf_s[-hs:], dim=0).unsqueeze(0)
                act_h = act_emb_gt[max(0, k + 1 - hs) : k + 1].unsqueeze(0)
                pred_raw = tmp_wrap.predict_next_raw(raw_h, act_h).squeeze(0)
                buf_s.append(pred_raw)
                if k == 0:
                    sim_1step_raw.append(float((pred_raw - sim_seq[k + 1]).pow(2).mean()))
                if k == 4:
                    sim_5step_raw.append(float((pred_raw - sim_seq[k + 1]).pow(2).mean()))

        emb_mse_init = float(np.mean(init_emb_mses))
        emb_mse_goal = float(np.mean(goal_emb_mses))
        gt_replay_succ = float(np.mean(gt_succs))
        gt_replay_pos_err = float(np.mean(gt_pos_errs))
        gt_replay_ang_err = float(np.mean(gt_ang_errs))
    else:
        env = ShiftedPushTEnv(action_block=cfg.action_block, with_target=True)
        probe_info, _ = env.reset(seed=51_000, physics=PhysicsConfig())
        env_dim = len(probe_info["obs"]["state"])

    # Verify nominal closed-loop CEM success on ShiftedPushTEnv reachable H5-trajectory goals (RH=5)
    planner = UnifiedCEMPlanner(tmp_wrap, CEMConfig())
    nom_adapter = NominalLeWMAdapter(tmp_wrap)
    nom_successes = []
    rh = cfg.receding_horizon
    for i in range(cfg.n_nominal_cl_eps):
        init_st, goal_st = _make_reachable_episode(
            env, 50_000 + i, PhysicsConfig(), rollout_blocks=5, h5_goal_pool=h5_goal_pool
        )
        succ, _, _ = _run_closed_loop_episode_diag(
            env,
            tmp_wrap,
            planner,
            "nominal",
            nom_adapter,
            PhysicsConfig(),
            None,
            seed=50_000 + i,
            n_blocks=cfg.eval_blocks,
            receding_horizon=rh,
            init_state=init_st,
            goal_state=goal_st,
        )
        nom_successes.append(float(succ))

    h5_rh5_success: float | None = None
    h5_rh5_pos_err: float | None = None
    h5_rh5_ang_err: float | None = None
    h5_rh5_cost_start: float | None = None
    h5_rh5_cost_end: float | None = None
    if replay_records:
        h5_succs_rh5 = []
        rh5_pos, rh5_ang, rh5_cs, rh5_ce = [], [], [], []
        for idx_r, (r_init, r_goal, _, _, _) in enumerate(replay_records):
            st_i_fit = _fit_state_dim(r_init, env_dim)
            st_g_fit = _fit_state_dim(r_goal, env_dim)
            succ_r5, _, info_r5 = _run_closed_loop_episode_diag(
                env,
                tmp_wrap,
                planner,
                "nominal",
                nom_adapter,
                PhysicsConfig(),
                None,
                seed=53_000 + idx_r,
                n_blocks=10,
                receding_horizon=rh,
                init_state=st_i_fit,
                goal_state=st_g_fit,
            )
            h5_succs_rh5.append(float(succ_r5))
            rh5_pos.append(info_r5["final_pos_err"])
            rh5_ang.append(info_r5["final_angle_err"])
            rh5_cs.append(info_r5["cem_cost_start"])
            rh5_ce.append(info_r5["cem_cost_end"])
        h5_rh5_success = float(np.mean(h5_succs_rh5))
        h5_rh5_pos_err = float(np.mean(rh5_pos))
        h5_rh5_ang_err = float(np.mean(rh5_ang))
        h5_rh5_cost_start = float(np.mean(rh5_cs))
        h5_rh5_cost_end = float(np.mean(rh5_ce))
    env.close()

    diag = {
        "action_mean": act_mean.tolist(),
        "action_std": act_std.tolist(),
        "nominal_whitener_frames": int(all_nom_emb.shape[0]),
        "cov_eigenvalue_stats": dict(tmp_whitener.eigenvalue_stats),
        "matched_with_target": matched_with_target,
        "h5_pix_shape": h5_pix_shape,
        "h5_render_l1_with_target_true": l1_wt_true,
        "h5_render_l1_with_target_false": l1_wt_false,
        "h5_emb_mse_init": emb_mse_init,
        "h5_emb_mse_goal": emb_mse_goal,
        "h5_gt_replay_success": gt_replay_succ,
        "h5_gt_replay_pos_err": gt_replay_pos_err,
        "h5_gt_replay_angle_err": gt_replay_ang_err,
        "nominal_sim_1step_raw_mse": float(np.mean(sim_1step_raw)) if sim_1step_raw else None,
        "nominal_sim_5step_raw_mse": float(np.mean(sim_5step_raw)) if sim_5step_raw else None,
        "nominal_h5_1step_raw_mse": float(np.mean(err_1step_raw)),
        "nominal_h5_5step_raw_mse": float(np.mean(err_5step_raw)),
        "nominal_h5_1step_diag_mse": float(np.mean(err_1step_diag)),
        "nominal_h5_5step_diag_mse": float(np.mean(err_5step_diag)),
        "nominal_h5_1step_wmse": float(np.mean(err_1step)),
        "nominal_h5_5step_wmse": float(np.mean(err_5step)),
        "nominal_closed_loop_success": float(np.mean(nom_successes)),
        "nominal_h5_replay_rh5_success": h5_rh5_success,
        "nominal_h5_replay_rh5_final_pos_err": h5_rh5_pos_err,
        "nominal_h5_replay_rh5_final_angle_err": h5_rh5_ang_err,
        "nominal_h5_replay_rh5_cem_cost_start": h5_rh5_cost_start,
        "nominal_h5_replay_rh5_cem_cost_end": h5_rh5_cost_end,
    }
    return tmp_wrap, diag, h5_goal_pool


def _fit_state_vec(st: np.ndarray, env_dim: int) -> np.ndarray:
    if len(st) == env_dim:
        return st.copy()
    if len(st) > env_dim:
        return st[:env_dim].copy()
    out = np.zeros(env_dim, dtype=np.float64)
    out[: len(st)] = st
    return out


def _make_reachable_episode(
    env: ShiftedPushTEnv,
    seed: int,
    phys: PhysicsConfig,
    mid_phys: PhysicsConfig | None = None,
    rollout_blocks: int = 5,
    h5_goal_pool: list[tuple[np.ndarray, np.ndarray]] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate an in-distribution reachable (init_state, goal_state) pair under the target physics."""
    init_state = np.zeros(5, dtype=np.float64)
    goal_state = np.zeros(5, dtype=np.float64)
    best_pair: tuple[np.ndarray, np.ndarray] | None = None
    best_disp = -1.0

    for attempt in range(5):
        s_try = seed + attempt * 10_000
        rng = np.random.default_rng(s_try + 333)
        use_h5 = bool(h5_goal_pool) and (attempt < 3)
        if use_h5:
            st_raw, gt_acts = h5_goal_pool[(seed + attempt * 97) % len(h5_goal_pool)]  # type: ignore[index]
            probe_info, _ = env.reset(seed=s_try, physics=phys)
            env_dim = len(probe_info["obs"]["state"])
            st_fit = _fit_state_vec(st_raw, env_dim)
            info0, _ = env.reset(seed=s_try, physics=phys, state=st_fit)
        else:
            info0, _ = env.reset(seed=s_try, physics=phys)
            gt_acts = None

        init_state = info0["obs"]["state"].copy()
        boost = 1.0 if attempt < 4 else 1.35
        for b in range(rollout_blocks):
            if mid_phys is not None and b == rollout_blocks // 2:
                env.set_physics(mid_phys)
            if gt_acts is not None and b < len(gt_acts):
                env.step_block(gt_acts[b])
            else:
                st = env.env._get_obs()
                to_blk = st[2:4] - st[:2]
                unit = to_blk / (float(np.linalg.norm(to_blk)) + 1e-6)
                act2d = np.clip(boost * 0.28 * unit + rng.normal(0.0, 0.08, size=2), -0.48, 0.48).astype(np.float32)
                env.step_block(np.tile(act2d, (env.action_block, 1)))
        goal_state = env.env._get_obs().copy()

        already_solved, _ = env.env.eval_state(goal_state, init_state)
        disp = float(np.linalg.norm(goal_state[2:4] - init_state[2:4]))
        ang_d = abs(float(goal_state[4] - init_state[4])) % (2.0 * np.pi)
        ang_err = min(ang_d, 2.0 * np.pi - ang_d)
        in_interior = bool(70.0 <= goal_state[2] <= 442.0 and 70.0 <= goal_state[3] <= 442.0)
        if not already_solved and in_interior and disp > best_disp:
            best_disp = disp
            best_pair = (init_state.copy(), goal_state.copy())
        if (not already_solved) and (disp >= 20.0 or ang_err >= 0.25) and in_interior:
            return init_state, goal_state
    return best_pair if best_pair is not None else (init_state, goal_state)


def _exploratory_block_action(env: ShiftedPushTEnv, rng: np.random.Generator, block_idx: int) -> np.ndarray:
    """Smooth in-distribution pushing & gentle free-space probes (within ~2.4 sigma of H5 std=0.21)."""
    p = float(rng.random())
    if p < 0.25:
        mean_a = rng.normal(0.0, 0.24, size=(1, 2))
        arr = mean_a + rng.normal(0.0, 0.05, size=(env.action_block, 2))
        return np.clip(arr, -0.50, 0.50).astype(np.float32)

    st = env.env._get_obs()
    agent_xy = st[:2]
    block_xy = st[2:4]
    if p < 0.45:
        # Gentle free-space / away probe matching counterfactual context regime
        if agent_xy[0] < 90.0 or agent_xy[0] > 422.0 or agent_xy[1] < 90.0 or agent_xy[1] > 422.0:
            dir_xy = np.array([256.0, 256.0], dtype=np.float32) - agent_xy
        else:
            dir_xy = agent_xy - block_xy
        unit = dir_xy / (float(np.linalg.norm(dir_xy)) + 1e-6)
        mag = float(rng.uniform(0.18, 0.30))
        a_single = np.clip(mag * unit + rng.normal(0.0, 0.05, size=2), -0.50, 0.50).astype(np.float32)
        return np.tile(a_single, (env.action_block, 1))

    goal_xy = env.env.goal_state[2:4]
    push_dir = goal_xy - block_xy
    push_unit = push_dir / (float(np.linalg.norm(push_dir)) + 1e-6)
    behind_pt = block_xy - 55.0 * push_unit
    dist_behind = float(np.linalg.norm(behind_pt - agent_xy))
    target_pt = behind_pt if dist_behind > 35.0 else (block_xy + 45.0 * push_unit)
    to_t = target_pt - agent_xy
    to_t_unit = to_t / (float(np.linalg.norm(to_t)) + 1e-6)
    mag = float(rng.uniform(0.22, 0.42))
    a_single = np.clip(mag * to_t_unit + rng.normal(0.0, 0.08, size=2), -0.50, 0.50).astype(np.float32)
    return np.tile(a_single, (env.action_block, 1))


def collect_offline_dataset(
    env: ShiftedPushTEnv,
    wrapper: FrozenLeWMWrapper,
    n_eps: int,
    n_blocks: int,
    regime: str,
    base_seed: int,
) -> dict[str, Tensor]:
    """Generate multi-world episodes and precompute frozen LeWM latents + 3-frame history + P_0 baseline."""
    device = wrapper.act_mean.device
    rng = np.random.default_rng(base_seed)
    raw_list, z_list, a10_list, aemb_list, rawnom_list, znom_list, hfeat_list, c_list = [], [], [], [], [], [], [], []
    hs = wrapper.history_size

    for ep in range(n_eps):
        phys, _ = sample_physics(rng, regime)
        _, rgb0 = env.reset(seed=base_seed + ep, physics=phys)
        rgbs = [rgb0]
        raw_acts = []
        for b in range(n_blocks):
            blk_a = _exploratory_block_action(env, rng, b)
            _, rgb_next, _, _ = env.step_block(blk_a)
            rgbs.append(rgb_next)
            raw_acts.append(blk_a)

        rgb_arr = np.stack(rgbs, axis=0)  # (T+1, 224, 224, 3)
        act_arr = torch.as_tensor(np.stack(raw_acts, axis=0), dtype=torch.float32, device=device)  # (T, 5, 2)
        raw_emb = wrapper.encode_rgb(rgb_arr)  # (T+1, 192)
        z_seq = wrapper.whiten(raw_emb)  # (T+1, 192)
        a_scaled = wrapper.scale_action_block(act_arr)  # (T, 10)
        a_emb = wrapper.encode_action_block(act_arr)  # (T, 192)
        h_feat = build_history_features_seq(raw_emb.unsqueeze(0), a_scaled.unsqueeze(0)).squeeze(0)  # (T, 596)

        # Frozen P_0 nominal predictions for each step k = 0..T-1
        raw_nom_steps, z_nom_steps = [], []
        for k in range(n_blocks):
            lo = max(0, k + 1 - hs)
            raw_h = raw_emb[lo : k + 1].unsqueeze(0)
            act_h = a_emb[lo : k + 1].unsqueeze(0)
            p_raw = wrapper.predict_next_raw(raw_h, act_h).squeeze(0)
            raw_nom_steps.append(p_raw)
            z_nom_steps.append(wrapper.whiten(p_raw))

        raw_list.append(raw_emb.cpu())
        z_list.append(z_seq.cpu())
        a10_list.append(a_scaled.cpu())
        aemb_list.append(a_emb.cpu())
        rawnom_list.append(torch.stack(raw_nom_steps, dim=0).cpu())
        znom_list.append(torch.stack(z_nom_steps, dim=0).cpu())
        hfeat_list.append(h_feat.cpu())
        c_list.append(torch.as_tensor(phys.to_oracle_vector(), dtype=torch.float32))

    return {
        "raw_emb": torch.stack(raw_list, dim=0),
        "z": torch.stack(z_list, dim=0),
        "a_scaled": torch.stack(a10_list, dim=0),
        "a_emb": torch.stack(aemb_list, dim=0),
        "raw_nom": torch.stack(rawnom_list, dim=0),
        "z_nom": torch.stack(znom_list, dim=0),
        "h_feat": torch.stack(hfeat_list, dim=0),
        "c_true": torch.stack(c_list, dim=0),
    }


def _split_train_val(data: dict[str, Tensor], train_frac: float = 0.9) -> tuple[dict[str, Tensor], dict[str, Tensor]]:
    n = data["raw_emb"].shape[0]
    if n < 2:
        return data, data
    n_tr = max(1, min(n - 1, int(round(train_frac * n))))
    return {k: v[:n_tr] for k, v in data.items()}, {k: v[n_tr:] for k, v in data.items()}


def collect_paired_counterfactuals(
    env: ShiftedPushTEnv,
    wrapper: FrozenLeWMWrapper,
    episodes_meta: list[tuple[int, PhysicsConfig]],
    context_blocks: int,
) -> list[dict[str, Any]]:
    """Run K context blocks, snapshot, and execute 6 cross-mode counterfactual branches."""
    device = wrapper.act_mean.device
    records = []
    for ep_idx, (seed, phys) in enumerate(episodes_meta):
        rng = np.random.default_rng(seed + 777)
        _, rgb0 = env.reset(seed=seed, physics=phys)
        rgbs = [rgb0]
        raw_acts = []
        ctx_contacts = 0
        # Use mostly non-contact/gentle prefix for half the episodes so unprobed contact branches exist
        gentle_prefix = (ep_idx % 2 == 0)
        for b in range(context_blocks):
            if gentle_prefix:
                st = env.env._get_obs()
                agent_xy = st[:2]
                if agent_xy[0] < 85.0 or agent_xy[0] > 427.0 or agent_xy[1] < 85.0 or agent_xy[1] > 427.0:
                    away_dir = np.array([256.0, 256.0], dtype=np.float32) - agent_xy
                else:
                    away_dir = agent_xy - st[2:4]
                away_dir = away_dir / (float(np.linalg.norm(away_dir)) + 1e-6)
                blk_a = np.tile(np.clip(0.20 * away_dir, -0.45, 0.45).astype(np.float32), (env.action_block, 1))
            else:
                blk_a = _exploratory_block_action(env, rng, b)
            _, rgb_n, _, info = env.step_block(blk_a)
            ctx_contacts += int(info.get("block_contacts", 0) > 0)
            rgbs.append(rgb_n)
            raw_acts.append(blk_a)

        snap = env.get_snapshot()
        st_k = env.env._get_obs()
        to_block = st_k[2:4] - st_k[:2]
        dist_blk = float(np.linalg.norm(to_block)) + 1e-6
        unit_to_blk = to_block / dist_blk
        ortho = np.array([-unit_to_blk[1], unit_to_blk[0]], dtype=np.float32)

        last_a = raw_acts[-1][0]
        cands_2d = [
            np.clip(0.45 * unit_to_blk, -0.48, 0.48),  # air -> contact / push
            np.clip(-0.40 * unit_to_blk, -0.48, 0.48),  # contact -> air / pull away
            np.clip(-last_a, -0.45, 0.45),  # reversed push
            np.clip(0.15 * unit_to_blk, -0.48, 0.48),  # gentle sub-threshold push
            np.clip(0.40 * ortho, -0.48, 0.48),  # orthogonal
            np.clip(-0.40 * ortho, -0.48, 0.48),  # opposite orthogonal
        ]

        raw_ctx = wrapper.encode_rgb(np.stack(rgbs, axis=0))  # (K+1, 192)
        act_ctx_arr = torch.as_tensor(np.stack(raw_acts, axis=0), dtype=torch.float32, device=device)
        a_scaled_ctx = wrapper.scale_action_block(act_ctx_arr)
        a_emb_ctx = wrapper.encode_action_block(act_ctx_arr)
        h_feat_ctx = build_history_features_seq(raw_ctx.unsqueeze(0), a_scaled_ctx.unsqueeze(0)).squeeze(0)
        hs = wrapper.history_size
        raw_nom_ctx, z_nom_ctx = [], []
        for k in range(context_blocks):
            lo = max(0, k + 1 - hs)
            p_raw = wrapper.predict_next_raw(raw_ctx[lo : k + 1].unsqueeze(0), a_emb_ctx[lo : k + 1].unsqueeze(0)).squeeze(0)
            raw_nom_ctx.append(p_raw)
            z_nom_ctx.append(wrapper.whiten(p_raw))

        ctx_emb_list = list(raw_ctx.unbind(dim=0))
        ctx_asc_list = list(a_scaled_ctx.unbind(dim=0))
        branches = []
        for a2d in cands_2d:
            env.restore_snapshot(snap)
            blk_cf = np.tile(a2d.astype(np.float32), (env.action_block, 1))
            _, rgb_gt, _, info_cf = env.step_block(blk_cf)
            raw_gt = wrapper.encode_rgb(rgb_gt).squeeze(0).cpu()
            z_gt = wrapper.whiten(raw_gt.to(device)).cpu()
            a_cf_t = torch.as_tensor(blk_cf, dtype=torch.float32, device=device).unsqueeze(0)
            a_cf_sc = wrapper.scale_action_block(a_cf_t).squeeze(0)
            a_cf_emb = wrapper.encode_action_block(a_cf_t).squeeze(0)
            h_feat_br = build_history_features_step(ctx_emb_list, ctx_asc_list, a_cf_sc).cpu()
            raw_in = raw_ctx[max(0, context_blocks + 1 - hs) :].unsqueeze(0)
            act_in = torch.cat([a_emb_ctx[max(0, context_blocks + 1 - hs) :], a_cf_emb.unsqueeze(0)], dim=0).unsqueeze(0)
            t_m = min(hs, raw_in.shape[1], act_in.shape[1])
            raw_nom_cf = wrapper.predict_next_raw(raw_in[:, -t_m:], act_in[:, -t_m:]).squeeze(0).cpu()
            z_nom_cf = wrapper.whiten(raw_nom_cf.to(device)).cpu()
            had_contact = bool(info_cf.get("block_contacts", 0) > 0)
            unprobed_contact = bool((ctx_contacts == 0) and had_contact)
            probed_freespace = bool((ctx_contacts >= 1) and (not had_contact))
            branches.append(
                {
                    "a_scaled": a_cf_sc.cpu(),
                    "a_emb": a_cf_emb.cpu(),
                    "h_feat": h_feat_br,
                    "raw_gt": raw_gt,
                    "raw_nom": raw_nom_cf,
                    "z_gt": z_gt,
                    "z_nom": z_nom_cf,
                    "had_contact": had_contact,
                    "unprobed_contact": unprobed_contact,
                    "probed_freespace": probed_freespace,
                }
            )

        records.append(
            {
                "seed": seed,
                "c_true": torch.as_tensor(phys.to_oracle_vector(), dtype=torch.float32),
                "raw_ctx": raw_ctx.cpu(),
                "z_ctx": wrapper.whiten(raw_ctx).cpu(),
                "a_scaled_ctx": a_scaled_ctx.cpu(),
                "a_emb_ctx": a_emb_ctx.cpu(),
                "raw_nom_ctx": torch.stack(raw_nom_ctx, dim=0).cpu(),
                "z_nom_ctx": torch.stack(z_nom_ctx, dim=0).cpu(),
                "h_feat_ctx": h_feat_ctx.cpu(),
                "branches": branches,
            }
        )
    return records


def _train_oracle(
    wrapper: FrozenLeWMWrapper,
    train_data: dict[str, Tensor],
    val_data: dict[str, Tensor],
    cfg: Stage1Config,
    seed: int,
    device: torch.device,
) -> OracleJEPAAdapter:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 101)
    model = OracleJEPAAdapter(wrapper).to(device)
    opt = torch.optim.AdamW(
        [
            {"params": model.head_parameters(), "lr": cfg.lr},
            {"params": model.backbone_parameters(), "lr": cfg.lr_backbone},
        ],
        weight_decay=cfg.weight_decay,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, cfg.epochs))

    tr_raw = train_data["raw_emb"].to(device)
    tr_aemb = train_data["a_emb"].to(device)
    tr_asc = train_data["a_scaled"].to(device)
    tr_hf = train_data["h_feat"].to(device)
    tr_c = train_data["c_true"].to(device)

    va_raw = val_data["raw_emb"].to(device)
    va_aemb = val_data["a_emb"].to(device)
    va_asc = val_data["a_scaled"].to(device)
    va_hf = val_data["h_feat"].to(device)
    va_c = val_data["c_true"].to(device)

    n, t_steps = tr_aemb.shape[0], tr_aemb.shape[1]
    t_val = min(2, max(0, t_steps - 2))
    hs = wrapper.history_size

    # Zero-init sanity check before any gradient step: Oracle(0) === P_0 identically
    model.eval()
    with torch.no_grad():
        lo_v = max(0, t_val + 1 - hs)
        nv_chk = min(8, va_raw.shape[0])
        emb_h = va_raw[:nv_chk, lo_v : t_val + 1]
        act_h = va_aemb[:nv_chk, lo_v : t_val + 1]
        p_ora = model.predict_next_raw(emb_h, act_h, va_hf[:nv_chk, t_val], va_c[:nv_chk])
        p_nom = wrapper.predict_next_raw(emb_h, act_h)
        zero_init_diff = float((p_ora - p_nom).abs().max().item())
        assert zero_init_diff < 1e-5, f"Oracle zero-init mismatch: {zero_init_diff}"

    def _eval_val() -> tuple[float, float, float]:
        model.eval()
        v_tot, v_1s, v_5s = [], [], []
        with torch.no_grad():
            for s in range(0, va_raw.shape[0], cfg.batch_size):
                e = min(s + cfg.batch_size, va_raw.shape[0])
                lt, l1, l5 = model.combined_loss(
                    va_raw[s:e], va_aemb[s:e], va_asc[s:e], va_hf[s:e], va_c[s:e], t_start=t_val, rollout_steps=5
                )
                v_tot.append(float(lt.item()))
                v_1s.append(float(l1.item()))
                v_5s.append(float(l5.item()))
        return float(np.mean(v_tot)), float(np.mean(v_1s)), float(np.mean(v_5s))

    val_init_loss, val_init_1step, val_init_5step = _eval_val()
    best_val = val_init_loss
    best_1step = val_init_1step
    best_5step = val_init_5step
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())

    epoch_losses: list[float] = []
    for ep in range(1, cfg.epochs + 1):
        model.train()
        perm = torch.randperm(n, device=device)
        batch_losses: list[float] = []
        for s in range(0, n, cfg.batch_size):
            idx = perm[s : s + cfg.batch_size]
            t_start = int(rng.integers(min(2, max(0, t_steps - 2)), max(3, t_steps - 4)))
            t_start = min(t_start, max(0, t_steps - 1))
            opt.zero_grad(set_to_none=True)
            loss, _, _ = model.combined_loss(
                tr_raw[idx], tr_aemb[idx], tr_asc[idx], tr_hf[idx], tr_c[idx], t_start=t_start, rollout_steps=5
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
            batch_losses.append(float(loss.item()))
        sched.step()
        epoch_losses.append(float(np.mean(batch_losses)))
        if (ep % 2 == 0) or (ep == cfg.epochs):
            cur_val, cur_1s, cur_5s = _eval_val()
            if cur_val < best_val:
                best_val = cur_val
                best_1step = cur_1s
                best_5step = cur_5s
                best_epoch = ep
                best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    model.zero_init_max_diff = zero_init_diff
    model.train_init_loss = epoch_losses[0] if epoch_losses else float("nan")
    model.train_final_loss = epoch_losses[-1] if epoch_losses else float("nan")
    model.val_init_loss = val_init_loss
    model.val_best_loss = best_val
    model.val_init_1step = val_init_1step
    model.val_best_1step = best_1step
    model.val_init_5step = val_init_5step
    model.val_best_5step = best_5step
    model.best_epoch = best_epoch
    return model.eval()


def _train_nig_cwm(
    wrapper: FrozenLeWMWrapper,
    train_data: dict[str, Tensor],
    val_data: dict[str, Tensor],
    cfg: Stage1Config,
    seed: int,
    device: torch.device,
) -> NIGCWMJEPAAdapter:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 202)
    model = NIGCWMJEPAAdapter(wrapper, r=cfg.r, beta=cfg.beta).to(device)
    opt = torch.optim.AdamW(
        [
            {"params": model.head_parameters(), "lr": cfg.lr},
            {"params": model.backbone_parameters(), "lr": cfg.lr_backbone},
        ],
        weight_decay=cfg.weight_decay,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, cfg.epochs))

    raw = train_data["raw_emb"].to(device)
    aemb = train_data["a_emb"].to(device)
    asc = train_data["a_scaled"].to(device)
    hf = train_data["h_feat"].to(device)

    v_raw = val_data["raw_emb"].to(device)
    v_aemb = val_data["a_emb"].to(device)
    v_asc = val_data["a_scaled"].to(device)
    v_hf = val_data["h_feat"].to(device)
    n, t_steps = aemb.shape[0], aemb.shape[1]
    t_val = min(2, max(0, t_steps - 2))

    def _eval_val() -> float:
        model.eval()
        vals = []
        for s in range(0, v_raw.shape[0], cfg.batch_size):
            e = min(s + cfg.batch_size, v_raw.shape[0])
            loss_v, _, _ = model.forward_sequence_with_rollout(
                v_raw[s:e], v_aemb[s:e], v_asc[s:e], v_hf[s:e], t_start=t_val, rollout_steps=5
            )
            vals.append(float(loss_v.detach().item()))
        return float(np.mean(vals))

    best_val = _eval_val()
    best_state = copy.deepcopy(model.state_dict())
    for ep in range(1, cfg.epochs + 1):
        model.train()
        perm = torch.randperm(n, device=device)
        for s in range(0, n, cfg.batch_size):
            idx = perm[s : s + cfg.batch_size]
            t_start = int(rng.integers(min(2, max(0, t_steps - 2)), max(3, t_steps - 4)))
            t_start = min(t_start, max(0, t_steps - 1))
            opt.zero_grad(set_to_none=True)
            loss, _, _ = model.forward_sequence_with_rollout(
                raw[idx], aemb[idx], asc[idx], hf[idx], t_start=t_start, rollout_steps=5
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
        sched.step()
        if (ep % 2 == 0) or (ep == cfg.epochs):
            cur_val = _eval_val()
            if cur_val < best_val:
                best_val = cur_val
                best_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return model.eval()


def _train_alpaca(
    wrapper: FrozenLeWMWrapper,
    train_data: dict[str, Tensor],
    val_data: dict[str, Tensor],
    cfg: Stage1Config,
    seed: int,
    device: torch.device,
) -> ALPaCAJEPAAdapter:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 303)
    model = ALPaCAJEPAAdapter(wrapper, r=cfg.r, beta=cfg.beta).to(device)
    opt = torch.optim.AdamW(
        [
            {"params": model.head_parameters(), "lr": cfg.lr},
            {"params": model.backbone_parameters(), "lr": cfg.lr_backbone},
        ],
        weight_decay=cfg.weight_decay,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, cfg.epochs))

    raw = train_data["raw_emb"].to(device)
    aemb = train_data["a_emb"].to(device)
    asc = train_data["a_scaled"].to(device)
    hf = train_data["h_feat"].to(device)

    v_raw = val_data["raw_emb"].to(device)
    v_aemb = val_data["a_emb"].to(device)
    v_asc = val_data["a_scaled"].to(device)
    v_hf = val_data["h_feat"].to(device)
    n, t_steps = aemb.shape[0], aemb.shape[1]
    t_val = min(2, max(0, t_steps - 2))

    def _eval_val() -> float:
        model.eval()
        vals = []
        with torch.no_grad():
            for s in range(0, v_raw.shape[0], cfg.batch_size):
                e = min(s + cfg.batch_size, v_raw.shape[0])
                loss_v, _ = model.forward_sequence_with_rollout(
                    v_raw[s:e], v_aemb[s:e], v_asc[s:e], v_hf[s:e], t_start=t_val, rollout_steps=5
                )
                vals.append(float(loss_v.item()))
        return float(np.mean(vals))

    best_val = _eval_val()
    best_state = copy.deepcopy(model.state_dict())
    for ep in range(1, cfg.epochs + 1):
        model.train()
        perm = torch.randperm(n, device=device)
        for s in range(0, n, cfg.batch_size):
            idx = perm[s : s + cfg.batch_size]
            t_start = int(rng.integers(min(2, max(0, t_steps - 2)), max(3, t_steps - 4)))
            t_start = min(t_start, max(0, t_steps - 1))
            opt.zero_grad(set_to_none=True)
            loss, _ = model.forward_sequence_with_rollout(
                raw[idx], aemb[idx], asc[idx], hf[idx], t_start=t_start, rollout_steps=5
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
        sched.step()
        if (ep % 2 == 0) or (ep == cfg.epochs):
            cur_val = _eval_val()
            if cur_val < best_val:
                best_val = cur_val
                best_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return model.eval()


def _train_lememoire(
    wrapper: FrozenLeWMWrapper,
    train_data: dict[str, Tensor],
    val_data: dict[str, Tensor],
    cfg: Stage1Config,
    seed: int,
    device: torch.device,
) -> LeMemoireAdapter:
    """Unsupervised Appendix A training: 80% same-world, 10% other-world, 10% empty, log-uniform size."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 999)
    model = LeMemoireAdapter(wrapper).to(device)
    opt = torch.optim.AdamW(
        [
            {"params": model.head_parameters(), "lr": cfg.lr},
            {"params": model.backbone_parameters(), "lr": cfg.lr_backbone},
        ],
        weight_decay=cfg.weight_decay,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, cfg.epochs))

    raw_emb = train_data["raw_emb"].to(device)  # (N, T+1, 192)
    a_emb = train_data["a_emb"].to(device)  # (N, T, 192)
    rnom = train_data["raw_nom"].to(device)
    all_rows = torch.cat([raw_emb[:, :-1], a_emb, raw_emb[:, 1:], raw_emb[:, 1:] - rnom], dim=-1)  # (N, T, 768)

    va_raw = val_data["raw_emb"].to(device)
    va_aemb = val_data["a_emb"].to(device)
    va_rnom = val_data["raw_nom"].to(device)
    va_rows = torch.cat([va_raw[:, :-1], va_aemb, va_raw[:, 1:], va_raw[:, 1:] - va_rnom], dim=-1)

    n_eps, t_steps = a_emb.shape[0], a_emb.shape[1]
    m_max = max(2, t_steps - 5)

    def _build_mem_batch(rows_src: Tensor, idx_list: list[int], t_start: int, rng_src: np.random.Generator) -> tuple[Tensor, Tensor]:
        n_src = rows_src.shape[0]
        bsz = len(idx_list)
        mem_rows = torch.zeros(bsz, m_max, 768, device=device)
        mem_mask = torch.zeros(bsz, m_max, dtype=torch.bool, device=device)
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
            mem_rows[bi, : len(chosen)] = rows_src[src_ep, chosen]
            mem_mask[bi, : len(chosen)] = True
        return mem_rows, mem_mask

    def _eval_val() -> float:
        model.eval()
        rng_v = np.random.default_rng(seed + 1999)
        t_v = min(2, max(0, t_steps - 5))
        vals = []
        with torch.no_grad():
            for s in range(0, va_raw.shape[0], cfg.batch_size):
                e = min(s + cfg.batch_size, va_raw.shape[0])
                mr, mm = _build_mem_batch(va_rows, list(range(s, e)), t_v, rng_v)
                vals.append(float(model.rollout_loss(va_raw[s:e], va_aemb[s:e], mr, mm, t_start=t_v, rollout_steps=5).item()))
        return float(np.mean(vals))

    best_val = _eval_val()
    best_state = copy.deepcopy(model.state_dict())
    for ep in range(1, cfg.epochs + 1):
        model.train()
        perm = torch.randperm(n_eps, device=device)
        for s in range(0, n_eps, cfg.batch_size):
            idx = perm[s : s + cfg.batch_size]
            t_start = int(rng.integers(min(2, max(0, t_steps - 5)), max(3, t_steps - 5)))
            mem_rows, mem_mask = _build_mem_batch(all_rows, idx.tolist(), t_start, rng)
            opt.zero_grad(set_to_none=True)
            loss = model.rollout_loss(raw_emb[idx], a_emb[idx], mem_rows, mem_mask, t_start=t_start, rollout_steps=5)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
        sched.step()
        if (ep % 2 == 0) or (ep == cfg.epochs):
            cur_val = _eval_val()
            if cur_val < best_val:
                best_val = cur_val
                best_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return model.eval()


def _run_closed_loop_episode_diag(
    env: ShiftedPushTEnv,
    wrapper: FrozenLeWMWrapper,
    planner: UnifiedCEMPlanner,
    arm: str,
    adapter: Any,
    phys: PhysicsConfig,
    mid_phys: PhysicsConfig | None,
    *,
    seed: int,
    n_blocks: int,
    receding_horizon: int = 5,
    tau_ood: float | None = None,
    init_state: np.ndarray | None = None,
    goal_state: np.ndarray | None = None,
    goal_rgb_override: np.ndarray | None = None,
) -> tuple[bool, float, dict[str, float]]:
    """Run one first-episode closed-loop PushT task with receding-horizon MPC + online adaptation."""
    device = wrapper.act_mean.device
    init_info, rgb0 = env.reset(seed=seed, physics=phys, state=init_state, goal_state=goal_state)
    goal_rgb = goal_rgb_override if goal_rgb_override is not None else init_info["goal_rgb"]
    raw_goal = wrapper.encode_rgb(goal_rgb).squeeze(0)
    raw0 = wrapper.encode_rgb(rgb0).squeeze(0)
    raw_hist = [raw0]
    act_emb_hist: list[Tensor] = []
    a_sc_hist: list[Tensor] = []

    if arm == "cwm":
        state_obj: Any = torch.zeros(1, wrapper.embed_dim, device=device)
    elif arm == "lememoire":
        mem_rows = torch.zeros(1, 0, 4 * wrapper.embed_dim, device=device)
        mem_mask = torch.zeros(1, 0, dtype=torch.bool, device=device)
        state_obj = (mem_rows, mem_mask)
    elif arm in ("alpaca", "nig_cwm", "nig_cwm_2f"):
        state_obj = adapter.init_state(1, device=device, dtype=torch.float32)
    elif arm == "oracle":
        state_obj = torch.as_tensor(phys.to_oracle_vector(), dtype=torch.float32, device=device).unsqueeze(0)
    else:
        state_obj = None

    hs = wrapper.history_size
    last_dist = float("inf")
    last_pos_err = float("inf")
    last_ang_err = float("inf")
    plan_queue: list[np.ndarray] = []
    warm_mean: Tensor | None = None
    cost_starts: list[float] = []
    cost_ends: list[float] = []
    rh = max(1, min(int(receding_horizon), planner.cfg.horizon))
    a_sc_dim = wrapper.action_block * 2

    for b in range(n_blocks):
        if mid_phys is not None and b == n_blocks // 2:
            env.set_physics(mid_phys)
            if arm == "oracle":
                state_obj = torch.as_tensor(mid_phys.to_oracle_vector(), dtype=torch.float32, device=device).unsqueeze(0)

        if not plan_queue:
            raw_t = torch.stack(raw_hist[-hs:], dim=0).unsqueeze(0)
            act_t = (
                torch.stack(act_emb_hist[-(hs - 1) :], dim=0).unsqueeze(0)
                if (len(act_emb_hist) > 0 and hs > 1)
                else torch.zeros(1, 0, wrapper.embed_dim, device=device)
            )
            a_sc_t = (
                torch.stack(a_sc_hist[-(hs - 1) :], dim=0).unsqueeze(0)
                if (len(a_sc_hist) > 0 and hs > 1)
                else torch.zeros(1, 0, a_sc_dim, device=device)
            )
            raw_plan, mean_seq = planner.plan_sequence(
                arm,
                adapter,
                state_obj,
                raw_t,
                act_t,
                a_sc_t,
                raw_goal,
                rng_seed=seed * 100 + b,
                tau_ood=tau_ood,
                init_mean=warm_mean,
            )
            cost_starts.append(float(planner.last_plan_stats.get("init_cost", float("nan"))))
            cost_ends.append(float(planner.last_plan_stats.get("final_cost", float("nan"))))
            plan_queue = [raw_plan[i] for i in range(rh)]
            warm_mean = mean_seq[rh:] if rh < mean_seq.shape[0] else None

        blk_raw = plan_queue.pop(0)
        obs, rgb_next, success, _ = env.step_block(blk_raw)
        cur_s = obs["state"]
        goal_s = env.env.goal_state
        _, last_dist = env.env.eval_state(goal_s, cur_s)
        last_pos_err = float(np.linalg.norm(goal_s[:4] - cur_s[:4]))
        ang_diff = abs(float(goal_s[4] - cur_s[4])) % (2.0 * np.pi)
        last_ang_err = min(ang_diff, 2.0 * np.pi - ang_diff)
        if success:
            return (
                True,
                float(last_dist),
                {
                    "final_pos_err": last_pos_err,
                    "final_angle_err": last_ang_err,
                    "cem_cost_start": cost_starts[0] if cost_starts else float("nan"),
                    "cem_cost_end": cost_ends[-1] if cost_ends else float("nan"),
                },
            )

        raw_next = wrapper.encode_rgb(rgb_next).squeeze(0)
        blk_t = torch.as_tensor(blk_raw, dtype=torch.float32, device=device).unsqueeze(0)
        a_sc = wrapper.scale_action_block(blk_t)  # (1, 10)
        a_emb = wrapper.encode_action_block(blk_t).squeeze(0)

        # Online update using actual observed transition (zero oracle labels for non-oracle)
        raw_in = torch.stack(raw_hist[-hs:], dim=0).unsqueeze(0)
        act_in = torch.stack((act_emb_hist + [a_emb])[-hs:], dim=0).unsqueeze(0)
        t_m = min(hs, raw_in.shape[1], act_in.shape[1])
        h_feat = build_history_features_step(
            [r.unsqueeze(0) for r in raw_hist],
            [a.unsqueeze(0) for a in a_sc_hist],
            a_sc,
        )

        if arm == "cwm":
            raw_nom_next = wrapper.predict_next_raw(raw_in[:, -t_m:], act_in[:, -t_m:])
            state_obj = raw_next.unsqueeze(0) - raw_nom_next
        elif arm == "lememoire":
            raw_nom_next = wrapper.predict_next_raw(raw_in[:, -t_m:], act_in[:, -t_m:])
            surprise = raw_next - raw_nom_next.squeeze(0)
            row = torch.cat([raw_hist[-1], a_emb, raw_next, surprise], dim=-1).view(1, 1, -1)
            mem_rows = torch.cat([state_obj[0], row], dim=1)
            mem_mask = torch.ones(1, mem_rows.shape[1], dtype=torch.bool, device=device)
            state_obj = (mem_rows, mem_mask)
        elif arm == "alpaca":
            with torch.no_grad():
                raw_base_next = adapter.backbone.forward_raw(raw_in[:, -t_m:], act_in[:, -t_m:])
                state_obj, _ = adapter.step(state_obj, h_feat, raw_base_next, raw_next.unsqueeze(0))
        elif arm in ("nig_cwm", "nig_cwm_2f"):
            with torch.no_grad():
                raw_base_next = adapter.backbone.forward_raw(raw_in[:, -t_m:], act_in[:, -t_m:])
            state_obj, _, _ = adapter.step(state_obj, h_feat, raw_base_next, raw_next.unsqueeze(0))

        raw_hist.append(raw_next)
        act_emb_hist.append(a_emb)
        a_sc_hist.append(a_sc.squeeze(0))

    return (
        False,
        float(last_dist),
        {
            "final_pos_err": last_pos_err,
            "final_angle_err": last_ang_err,
            "cem_cost_start": cost_starts[0] if cost_starts else float("nan"),
            "cem_cost_end": cost_ends[-1] if cost_ends else float("nan"),
        },
    )


def _run_closed_loop_episode(
    env: ShiftedPushTEnv,
    wrapper: FrozenLeWMWrapper,
    planner: UnifiedCEMPlanner,
    arm: str,
    adapter: Any,
    phys: PhysicsConfig,
    mid_phys: PhysicsConfig | None,
    *,
    seed: int,
    n_blocks: int,
    receding_horizon: int = 5,
    tau_ood: float | None = None,
    init_state: np.ndarray | None = None,
    goal_state: np.ndarray | None = None,
) -> tuple[bool, float]:
    """Run one first-episode closed-loop PushT task with online adaptation."""
    succ, dist, _ = _run_closed_loop_episode_diag(
        env,
        wrapper,
        planner,
        arm,
        adapter,
        phys,
        mid_phys,
        seed=seed,
        n_blocks=n_blocks,
        receding_horizon=receding_horizon,
        tau_ood=tau_ood,
        init_state=init_state,
        goal_state=goal_state,
    )
    return succ, dist


def _eval_counterfactuals(
    cf_records: list[dict[str, Any]],
    wrapper: FrozenLeWMWrapper,
    arm: str,
    adapter: Any,
    device: torch.device,
) -> dict[str, Any]:
    """Evaluate counterfactual MSE in raw, diag_std, and ZCA spaces plus Factor 1 / Factor 2 stats."""
    ep_mses_raw, ep_mses_diag, ep_mses_zca = [], [], []
    f1_unprobed_contact, f1_probed_free = [], []
    f2_vals = []
    for rec in cf_records:
        raw_ctx = rec["raw_ctx"].unsqueeze(0).to(device)
        a_emb_ctx = rec["a_emb_ctx"].unsqueeze(0).to(device)
        raw_nom_ctx = rec["raw_nom_ctx"].unsqueeze(0).to(device)
        h_ctx = rec["h_feat_ctx"].unsqueeze(0).to(device)
        c_true = rec["c_true"].unsqueeze(0).to(device)

        if arm == "cwm":
            last_res = raw_ctx[:, -1] - raw_nom_ctx[:, -1]
        elif arm == "lememoire":
            surp = raw_ctx[:, 1:] - raw_nom_ctx
            mem_rows = torch.cat([raw_ctx[:, :-1], a_emb_ctx, raw_ctx[:, 1:], surp], dim=-1)
            mem_mask = torch.ones(1, mem_rows.shape[1], dtype=torch.bool, device=device)
            with torch.no_grad():
                e_hat = adapter.read_memory(mem_rows, mem_mask)
        elif arm == "alpaca":
            with torch.no_grad():
                raw_base_ctx = adapter.backbone.forward_seq_raw(raw_ctx, a_emb_ctx)
                _, st = adapter.forward_sequence(raw_ctx, h_ctx, raw_base_ctx)
        elif arm == "nig_cwm":
            with torch.no_grad():
                raw_base_ctx = adapter.backbone.forward_seq_raw(raw_ctx, a_emb_ctx)
            _, st, _ = adapter.forward_sequence(raw_ctx, h_ctx, raw_base_ctx)
        elif arm == "oracle":
            with torch.no_grad():
                e_oracle = adapter.cond_offset(c_true)

        b_raw, b_diag, b_zca = [], [], []
        hs = wrapper.history_size
        for br in rec["branches"]:
            raw_gt = br["raw_gt"].to(device)
            raw_nom = br["raw_nom"].unsqueeze(0).to(device)
            h_br = br["h_feat"].unsqueeze(0).to(device)
            a_emb = br["a_emb"].unsqueeze(0).to(device)
            raw_in = raw_ctx[:, -hs:]
            act_in = torch.cat([a_emb_ctx[:, -(hs - 1) :] if hs > 1 else a_emb_ctx[:, :0], a_emb.unsqueeze(1)], dim=1)
            t_m = min(hs, raw_in.shape[1], act_in.shape[1])

            if arm == "nominal":
                raw_cf = raw_nom.squeeze(0)
            elif arm == "cwm":
                raw_cf = (raw_nom + last_res).squeeze(0)
            elif arm == "lememoire":
                with torch.no_grad():
                    raw_cf = adapter.predict_next_raw(raw_in[:, -t_m:], act_in[:, -t_m:], e_hat).squeeze(0)
            elif arm == "alpaca":
                with torch.no_grad():
                    raw_base_cf = adapter.backbone.forward_raw(raw_in[:, -t_m:], act_in[:, -t_m:])
                    raw_cf, _, f2 = adapter.counterfactual_certificate(st, h_br, raw_base_cf)
                    raw_cf = raw_cf.squeeze(0)
            elif arm == "nig_cwm":
                with torch.no_grad():
                    raw_base_cf = adapter.backbone.forward_raw(raw_in[:, -t_m:], act_in[:, -t_m:])
                    raw_cf, f1, f2 = adapter.counterfactual_certificate(st, h_br, raw_base_cf)
                    raw_cf = raw_cf.squeeze(0)
                if br["unprobed_contact"]:
                    f1_unprobed_contact.append(float(f1.item()))
                elif br["probed_freespace"]:
                    f1_probed_free.append(float(f1.item()))
            elif arm == "oracle":
                with torch.no_grad():
                    raw_cf = adapter.predict_next_raw(
                        raw_in[:, -t_m:], act_in[:, -t_m:], h_br, c_true, cond_add=e_oracle
                    ).squeeze(0)
            else:
                raise ValueError(f"Unknown arm: {arm}")

            b_raw.append(float((raw_cf - raw_gt).pow(2).mean().item()))
            b_diag.append(float((wrapper.standardize_diag(raw_cf) - wrapper.standardize_diag(raw_gt)).pow(2).mean().item()))
            b_zca.append(float((wrapper.whiten(raw_cf) - wrapper.whiten(raw_gt)).pow(2).mean().item()))
        if arm in ("nig_cwm", "alpaca"):
            f2_vals.append(float(f2.item()))
        ep_mses_raw.append(float(np.mean(b_raw)))
        ep_mses_diag.append(float(np.mean(b_diag)))
        ep_mses_zca.append(float(np.mean(b_zca)))

    return {
        "ep_mses": ep_mses_raw,
        "ep_mses_diag": ep_mses_diag,
        "ep_mses_zca": ep_mses_zca,
        "mean_mse": float(np.mean(ep_mses_raw)),
        "mean_mse_diag": float(np.mean(ep_mses_diag)),
        "mean_mse_zca": float(np.mean(ep_mses_zca)),
        "f1_unprobed_contact": f1_unprobed_contact,
        "f1_probed_free": f1_probed_free,
        "f2_vals": f2_vals,
    }


def _eval_f2_episodes(wrapper, model, raw_eps: Tensor, h_eps: Tensor, act_eps: Tensor, device: torch.device) -> list[float]:
    vals = []
    for i in range(raw_eps.shape[0]):
        if isinstance(model, NIGCWMJEPAAdapter):
            with torch.no_grad():
                _, st, _ = model.forward_sequence(
                    raw_eps[i : i + 1].to(device), h_eps[i : i + 1].to(device), act_emb_seq=act_eps[i : i + 1].to(device)
                )
            vals.append(float((st.s / (st.nu - 2.0).clamp(min=1e-3)).item()))
        else:
            vals.append(float(model.sigma_sq.item()))
    return vals


def run_stage1(
    weights_path: Path,
    config_path: Path,
    h5_zst_path: Path,
    out_dir: Path,
    *,
    cfg: Stage1Config | None = None,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    cfg = cfg or Stage1Config()

    h5_path = decompress_h5_zst(h5_zst_path, h5_zst_path.with_suffix(""))
    lewm_model = load_frozen_lewm(weights_path, config_path, expected_weights_sha256=LEWM_WEIGHTS_SHA256, device=device)
    wrapper, nom_diag, h5_goal_pool = fit_whitener_and_verify_nominal(lewm_model, h5_path, cfg, device)
    nom_diag["h5_goal_pool_size"] = len(h5_goal_pool)
    print("Preflight nominal diagnostics:", json.dumps(nom_diag, indent=2), flush=True)
    (out_dir / "preflight_diagnostics.json").write_text(json.dumps(nom_diag, indent=2) + "\n")

    if cfg.enable_preflight_fail_fast:
        raw_mse_bad = nom_diag["nominal_h5_1step_raw_mse"] > 0.05
        cl_sim = nom_diag["nominal_closed_loop_success"]
        cl_bad = cl_sim < 0.70
        if raw_mse_bad or cl_bad:
            res = {
                "verdict": "PREFLIGHT_FAIL",
                "reason": {
                    "raw_mse_bad": bool(raw_mse_bad),
                    "cl_bad": bool(cl_bad),
                    "nominal_h5_1step_raw_mse": nom_diag["nominal_h5_1step_raw_mse"],
                    "nominal_h5_1step_wmse": nom_diag["nominal_h5_1step_wmse"],
                    "nominal_closed_loop_success": cl_sim,
                    "nominal_h5_replay_rh5_success": nom_diag.get("nominal_h5_replay_rh5_success"),
                },
                "elapsed_seconds": time.time() - t0,
                "nominal_diagnostics": nom_diag,
            }
            (out_dir / "stage1_results.json").write_text(json.dumps(res, indent=2) + "\n")
            return res

    env = ShiftedPushTEnv(action_block=cfg.action_block, with_target=bool(nom_diag.get("matched_with_target", True)))
    planner = UnifiedCEMPlanner(wrapper, CEMConfig())

    all_multiworld = collect_offline_dataset(env, wrapper, cfg.n_train_eps, cfg.train_blocks, "train", base_seed=10_000)
    train_data, val_data = _split_train_val(all_multiworld, train_frac=0.9)
    val_inrange = collect_offline_dataset(env, wrapper, cfg.n_val_inrange_eps, cfg.eval_blocks, "regime1_mult", base_seed=20_000)

    # Generate fixed paired episode specs (with guaranteed-reachable goals) across 4 regimes
    regime_specs: dict[str, list[tuple[int, PhysicsConfig, PhysicsConfig | None, np.ndarray, np.ndarray]]] = {}
    for r_idx, reg in enumerate(["regime1_mult", "regime2_switch", "regime3_ood", "regime4_midswitch"]):
        rng_r = np.random.default_rng(30_000 + r_idx * 1_000)
        specs = []
        r_blocks = 8 if reg == "regime4_midswitch" else 5
        for ep in range(cfg.n_eval_eps):
            sd = 40_000 + r_idx * 1_000 + ep
            p1, p2 = sample_physics(rng_r, reg)
            init_st, goal_st = _make_reachable_episode(
                env, sd, p1, p2, rollout_blocks=r_blocks, h5_goal_pool=h5_goal_pool
            )
            specs.append((sd, p1, p2, init_st, goal_st))
        regime_specs[reg] = specs

    r1_cf = collect_paired_counterfactuals(env, wrapper, [(s, p1) for s, p1, _, _, _ in regime_specs["regime1_mult"]], cfg.cf_context_blocks)
    r2_cf = collect_paired_counterfactuals(env, wrapper, [(s, p1) for s, p1, _, _, _ in regime_specs["regime2_switch"]], cfg.cf_context_blocks)
    r3_data = collect_offline_dataset(env, wrapper, cfg.n_eval_eps, cfg.eval_blocks, "regime3_ood", base_seed=60_000)
    r1_ood_data = collect_offline_dataset(env, wrapper, cfg.n_eval_eps, cfg.eval_blocks, "regime1_mult", base_seed=70_000)

    # === GATE 0: Oracle Headroom Check (Run First) ===
    nom_adapter = NominalLeWMAdapter(wrapper)
    cwm_adapter = CWMAdapter(wrapper)
    oracle_s0 = _train_oracle(wrapper, train_data, val_data, cfg, seed=0, device=device)

    gate0_cl: dict[str, dict[str, list[float]]] = {}
    for arm_name, adp in [("nominal", nom_adapter), ("cwm", cwm_adapter), ("oracle", oracle_s0)]:
        gate0_cl[arm_name] = {}
        for reg in ("regime1_mult", "regime2_switch"):
            succs = [
                float(
                    _run_closed_loop_episode(
                        env,
                        wrapper,
                        planner,
                        arm_name,
                        adp,
                        p1,
                        p2,
                        seed=sd,
                        n_blocks=cfg.eval_blocks,
                        receding_horizon=cfg.receding_horizon,
                        init_state=ist,
                        goal_state=gst,
                    )[0]
                )
                for sd, p1, p2, ist, gst in regime_specs[reg]
            ]
            gate0_cl[arm_name][reg] = succs

    gate0_cf: dict[str, dict[str, dict[str, Any]]] = {}
    for arm_name, adp in [("nominal", nom_adapter), ("cwm", cwm_adapter), ("oracle", oracle_s0)]:
        gate0_cf[arm_name] = {
            "regime1_mult": _eval_counterfactuals(r1_cf, wrapper, arm_name, adp, device),
            "regime2_switch": _eval_counterfactuals(r2_cf, wrapper, arm_name, adp, device),
        }

    ora_cl_mean = float(np.mean(gate0_cl["oracle"]["regime1_mult"] + gate0_cl["oracle"]["regime2_switch"]))
    nom_cl_mean = float(np.mean(gate0_cl["nominal"]["regime1_mult"] + gate0_cl["nominal"]["regime2_switch"]))
    cwm_cl_mean = float(np.mean(gate0_cl["cwm"]["regime1_mult"] + gate0_cl["cwm"]["regime2_switch"]))

    def _combine_cf(arm_n: str, key: str) -> np.ndarray:
        return np.array(gate0_cf[arm_n]["regime1_mult"][key] + gate0_cf[arm_n]["regime2_switch"][key], dtype=np.float64)

    ora_raw_arr, nom_raw_arr, cwm_raw_arr = _combine_cf("oracle", "ep_mses"), _combine_cf("nominal", "ep_mses"), _combine_cf("cwm", "ep_mses")
    ora_diag_arr, nom_diag_arr, cwm_diag_arr = _combine_cf("oracle", "ep_mses_diag"), _combine_cf("nominal", "ep_mses_diag"), _combine_cf("cwm", "ep_mses_diag")
    ora_zca_arr, nom_zca_arr, cwm_zca_arr = _combine_cf("oracle", "ep_mses_zca"), _combine_cf("nominal", "ep_mses_zca"), _combine_cf("cwm", "ep_mses_zca")

    ora_cf_mean = float(ora_raw_arr.mean())
    nom_cf_mean = float(nom_raw_arr.mean())
    cwm_cf_mean = float(cwm_raw_arr.mean())
    ora_cf_diag = float(ora_diag_arr.mean())
    nom_cf_diag = float(nom_diag_arr.mean())
    cwm_cf_diag = float(cwm_diag_arr.mean())
    ora_cf_zca = float(ora_zca_arr.mean())
    nom_cf_zca = float(nom_zca_arr.mean())
    cwm_cf_zca = float(cwm_zca_arr.mean())

    cl_gain_vs_nom = ora_cl_mean - nom_cl_mean
    cl_gain_vs_cwm = ora_cl_mean - cwm_cl_mean
    cf_red_vs_nom = (nom_cf_mean - ora_cf_mean) / max(nom_cf_mean, 1e-8)
    cf_red_vs_cwm = (cwm_cf_mean - ora_cf_mean) / max(cwm_cf_mean, 1e-8)
    cf_red_diag_vs_nom = (nom_cf_diag - ora_cf_diag) / max(nom_cf_diag, 1e-8)
    cf_red_diag_vs_cwm = (cwm_cf_diag - ora_cf_diag) / max(cwm_cf_diag, 1e-8)
    cf_red_zca_vs_nom = (nom_cf_zca - ora_cf_zca) / max(nom_cf_zca, 1e-8)
    cf_red_zca_vs_cwm = (cwm_cf_zca - ora_cf_zca) / max(cwm_cf_zca, 1e-8)

    gate0_pass = ((cl_gain_vs_nom >= 0.15 and cl_gain_vs_cwm >= 0.15) or (cf_red_vs_nom >= 0.30 and cf_red_vs_cwm >= 0.30))
    gate0_summary = {
        "primary_space": "raw",
        "receding_horizon": cfg.receding_horizon,
        "oracle_zero_init_max_diff": float(getattr(oracle_s0, "zero_init_max_diff", float("nan"))),
        "oracle_train_init_loss": float(getattr(oracle_s0, "train_init_loss", float("nan"))),
        "oracle_train_final_loss": float(getattr(oracle_s0, "train_final_loss", float("nan"))),
        "oracle_val_init_loss": float(getattr(oracle_s0, "val_init_loss", float("nan"))),
        "oracle_val_best_loss": float(getattr(oracle_s0, "val_best_loss", float("nan"))),
        "oracle_val_init_1step": float(getattr(oracle_s0, "val_init_1step", float("nan"))),
        "oracle_val_best_1step": float(getattr(oracle_s0, "val_best_1step", float("nan"))),
        "oracle_val_init_5step": float(getattr(oracle_s0, "val_init_5step", float("nan"))),
        "oracle_val_best_5step": float(getattr(oracle_s0, "val_best_5step", float("nan"))),
        "oracle_best_epoch": int(getattr(oracle_s0, "best_epoch", -1)),
        "oracle_cl_success": ora_cl_mean,
        "nominal_cl_success": nom_cl_mean,
        "cwm_cl_success": cwm_cl_mean,
        "oracle_cl_success_r1": float(np.mean(gate0_cl["oracle"]["regime1_mult"])),
        "nominal_cl_success_r1": float(np.mean(gate0_cl["nominal"]["regime1_mult"])),
        "oracle_cl_success_r2": float(np.mean(gate0_cl["oracle"]["regime2_switch"])),
        "nominal_cl_success_r2": float(np.mean(gate0_cl["nominal"]["regime2_switch"])),
        "oracle_cf_mse_raw": ora_cf_mean,
        "nominal_cf_mse_raw": nom_cf_mean,
        "cwm_cf_mse_raw": cwm_cf_mean,
        "oracle_cf_mse_raw_r1": float(gate0_cf["oracle"]["regime1_mult"]["mean_mse"]),
        "nominal_cf_mse_raw_r1": float(gate0_cf["nominal"]["regime1_mult"]["mean_mse"]),
        "oracle_cf_mse_raw_r2": float(gate0_cf["oracle"]["regime2_switch"]["mean_mse"]),
        "nominal_cf_mse_raw_r2": float(gate0_cf["nominal"]["regime2_switch"]["mean_mse"]),
        "oracle_cf_mse_diag": ora_cf_diag,
        "nominal_cf_mse_diag": nom_cf_diag,
        "cwm_cf_mse_diag": cwm_cf_diag,
        "oracle_cf_mse_zca": ora_cf_zca,
        "nominal_cf_mse_zca": nom_cf_zca,
        "cwm_cf_mse_zca": cwm_cf_zca,
        "cl_gain_vs_nominal_pp": 100.0 * cl_gain_vs_nom,
        "cl_gain_vs_cwm_pp": 100.0 * cl_gain_vs_cwm,
        "cf_red_raw_vs_nominal": cf_red_vs_nom,
        "cf_red_raw_vs_cwm": cf_red_vs_cwm,
        "cf_red_diag_vs_nominal": cf_red_diag_vs_nom,
        "cf_red_diag_vs_cwm": cf_red_diag_vs_cwm,
        "cf_red_zca_vs_nominal": cf_red_zca_vs_nom,
        "cf_red_zca_vs_cwm": cf_red_zca_vs_cwm,
        "ci_raw_nom_minus_ora": paired_bootstrap_ci(nom_raw_arr - ora_raw_arr, n_boot=2000, seed=10),
        "ci_diag_nom_minus_ora": paired_bootstrap_ci(nom_diag_arr - ora_diag_arr, n_boot=2000, seed=11),
        "ci_zca_nom_minus_ora": paired_bootstrap_ci(nom_zca_arr - ora_zca_arr, n_boot=2000, seed=12),
        "passed": gate0_pass,
    }
    print("Gate 0 summary:", json.dumps(gate0_summary, indent=2), flush=True)
    (out_dir / "gate0_summary.json").write_text(json.dumps(gate0_summary, indent=2) + "\n")

    if not gate0_pass:
        res = {
            "verdict": "GATE0_CONFIRMED_NO_HEADROOM",
            "elapsed_seconds": time.time() - t0,
            "nominal_diagnostics": nom_diag,
            "gate0": gate0_summary,
        }
        (out_dir / "stage1_results.json").write_text(json.dumps(res, indent=2) + "\n")
        env.close()
        return res

    # === 3-SEED TRAINING & EVALUATION (GATES 1-3) ===
    seed_records = []
    cl_all: dict[str, dict[str, list[float]]] = {
        arm: {reg: [] for reg in regime_specs}
        for arm in ("nominal", "cwm", "alpaca", "lememoire", "nig_cwm", "nig_cwm_2f", "oracle")
    }
    cf_all: dict[str, list[float]] = {arm: [] for arm in ("nominal", "cwm", "alpaca", "lememoire", "nig_cwm", "oracle")}
    cf_diag_all: dict[str, list[float]] = {arm: [] for arm in ("nominal", "cwm", "alpaca", "lememoire", "nig_cwm", "oracle")}
    cf_zca_all: dict[str, list[float]] = {arm: [] for arm in ("nominal", "cwm", "alpaca", "lememoire", "nig_cwm", "oracle")}
    cf_r1_all: dict[str, list[float]] = {arm: [] for arm in ("nominal", "cwm", "alpaca", "lememoire", "nig_cwm", "oracle")}
    cf_r2_all: dict[str, list[float]] = {arm: [] for arm in ("nominal", "cwm", "alpaca", "lememoire", "nig_cwm", "oracle")}
    f1_pos_all, f1_neg_all = [], []
    f2_r1_all, f2_r3_all, f2_alp_r1_all, f2_alp_r3_all = [], [], [], []
    alpaca_r1_cl, nominal_r1_cl = [], []

    for seed in cfg.seeds:
        print(f"Training seed {seed}...", flush=True)
        nig = _train_nig_cwm(wrapper, train_data, val_data, cfg, seed, device)
        alp = _train_alpaca(wrapper, train_data, val_data, cfg, seed, device)
        mem = _train_lememoire(wrapper, train_data, val_data, cfg, seed, device)
        ora = oracle_s0 if seed == 0 else _train_oracle(wrapper, train_data, val_data, cfg, seed, device)

        val_f2 = _eval_f2_episodes(wrapper, nig, val_inrange["raw_emb"], val_inrange["h_feat"], val_inrange["a_emb"], device)
        tau_ood = float(np.percentile(val_f2, 99.0))

        # Gate 1: F2 OOD separation (R3 vs R1) & F1 contact separation
        f2_r1 = _eval_f2_episodes(wrapper, nig, r1_ood_data["raw_emb"], r1_ood_data["h_feat"], r1_ood_data["a_emb"], device)
        f2_r3 = _eval_f2_episodes(wrapper, nig, r3_data["raw_emb"], r3_data["h_feat"], r3_data["a_emb"], device)
        f2_alp_r1 = _eval_f2_episodes(wrapper, alp, r1_ood_data["raw_emb"], r1_ood_data["h_feat"], r1_ood_data["a_emb"], device)
        f2_alp_r3 = _eval_f2_episodes(wrapper, alp, r3_data["raw_emb"], r3_data["h_feat"], r3_data["a_emb"], device)
        f2_r1_all.extend(f2_r1)
        f2_r3_all.extend(f2_r3)
        f2_alp_r1_all.extend(f2_alp_r1)
        f2_alp_r3_all.extend(f2_alp_r3)

        # Gate 2: Paired counterfactuals across Regimes 1 & 2 (raw primary + diag_std & ZCA)
        for arm_name, adp in [("nominal", nom_adapter), ("cwm", cwm_adapter), ("alpaca", alp), ("lememoire", mem), ("nig_cwm", nig), ("oracle", ora)]:
            c1 = _eval_counterfactuals(r1_cf, wrapper, arm_name, adp, device)
            c2 = _eval_counterfactuals(r2_cf, wrapper, arm_name, adp, device)
            cf_r1_all[arm_name].extend(c1["ep_mses"])
            cf_r2_all[arm_name].extend(c2["ep_mses"])
            cf_all[arm_name].extend(c1["ep_mses"] + c2["ep_mses"])
            cf_diag_all[arm_name].extend(c1["ep_mses_diag"] + c2["ep_mses_diag"])
            cf_zca_all[arm_name].extend(c1["ep_mses_zca"] + c2["ep_mses_zca"])
            if arm_name == "nig_cwm":
                f1_pos_all.extend(c1["f1_unprobed_contact"] + c2["f1_unprobed_contact"])
                f1_neg_all.extend(c1["f1_probed_free"] + c2["f1_probed_free"])

        # Gate 3: Closed-loop across all 4 regimes (official RH=5)
        for reg, specs in regime_specs.items():
            reg_blocks = 16 if reg == "regime4_midswitch" else cfg.eval_blocks
            for arm_name, adp in [
                ("nominal", nom_adapter),
                ("cwm", cwm_adapter),
                ("alpaca", alp),
                ("lememoire", mem),
                ("nig_cwm", nig),
                ("nig_cwm_2f", nig),
                ("oracle", ora),
            ]:
                if arm_name in ("nominal", "cwm") and seed > 0:
                    cl_all[arm_name][reg].extend(cl_all[arm_name][reg][: cfg.n_eval_eps])
                    continue
                if arm_name in ("nominal", "cwm") and reg in ("regime1_mult", "regime2_switch"):
                    cl_all[arm_name][reg].extend(gate0_cl[arm_name][reg])
                    continue
                if arm_name == "oracle" and seed == 0 and reg in ("regime1_mult", "regime2_switch"):
                    cl_all[arm_name][reg].extend(gate0_cl["oracle"][reg])
                    continue
                succs = [
                    float(
                        _run_closed_loop_episode(
                            env,
                            wrapper,
                            planner,
                            arm_name,
                            adp,
                            p1,
                            p2,
                            seed=sd,
                            n_blocks=reg_blocks,
                            receding_horizon=cfg.receding_horizon,
                            tau_ood=tau_ood if arm_name == "nig_cwm_2f" else None,
                            init_state=ist,
                            goal_state=gst,
                        )[0]
                    )
                    for sd, p1, p2, ist, gst in specs
                ]
                cl_all[arm_name][reg].extend(succs)

        alpaca_r1_cl.append(float(np.mean(cl_all["alpaca"]["regime1_mult"][-cfg.n_eval_eps :])))
        nominal_r1_cl.append(float(np.mean(cl_all["nominal"]["regime1_mult"][-cfg.n_eval_eps :])))
        seed_records.append(
            {
                "seed": seed,
                "tau_ood_99": tau_ood,
                "f2_auroc_nig": compute_auroc(np.array(f2_r1), np.array(f2_r3)),
                "f2_auroc_alpaca": compute_auroc(np.array(f2_alp_r1), np.array(f2_alp_r3)),
            }
        )

    env.close()

    # Aggregate Gates 1, 2, 3
    f2_auroc = compute_auroc(np.array(f2_r1_all), np.array(f2_r3_all))
    f2_alp_auroc = compute_auroc(np.array(f2_alp_r1_all), np.array(f2_alp_r3_all))
    f1_auroc = compute_auroc(np.array(f1_neg_all), np.array(f1_pos_all)) if (f1_pos_all and f1_neg_all) else float("nan")
    gate1_pass = bool((f2_auroc >= 0.90) and (f1_auroc >= 0.85))

    cf_nig = np.array(cf_all["nig_cwm"])
    cf_alp = np.array(cf_all["alpaca"])
    cf_cwm = np.array(cf_all["cwm"])
    cf_red_alp = float((cf_alp.mean() - cf_nig.mean()) / max(cf_alp.mean(), 1e-8))
    cf_red_cwm = float((cf_cwm.mean() - cf_nig.mean()) / max(cf_cwm.mean(), 1e-8))
    gate2_pass = bool((cf_red_alp >= 0.25) and (cf_red_cwm >= 0.50))

    # Gate 3: ShiftedWorlds (R1+R2) + R4 mid-episode switch
    def _gather_g3(arm_name: str) -> np.ndarray:
        return np.array(cl_all[arm_name]["regime1_mult"] + cl_all[arm_name]["regime2_switch"] + cl_all[arm_name]["regime4_midswitch"])

    g3_nig = _gather_g3("nig_cwm_2f")
    g3_nig_std = _gather_g3("nig_cwm")
    g3_mem = _gather_g3("lememoire")
    g3_alp = _gather_g3("alpaca")
    ci_vs_mem = paired_bootstrap_ci(100.0 * (g3_nig - g3_mem), n_boot=2000, seed=0)
    ci_vs_alp = paired_bootstrap_ci(100.0 * (g3_nig - g3_alp), n_boot=2000, seed=1)
    gate3_pass = bool((ci_vs_mem["mean"] >= 6.0 and ci_vs_mem["ci_low"] > 0.0) and (ci_vs_alp["mean"] > 3.0 and ci_vs_alp["ci_low"] > 0.0))

    # Hard Kill Rule
    killed = bool((not gate1_pass) or (not gate2_pass) or (not gate3_pass) or (ci_vs_mem["mean"] <= 3.0) or (ci_vs_alp["mean"] <= 3.0))
    overall_verdict = "KILL" if killed else "PASS"

    # Diagnostic Plots
    plt.figure(figsize=(6, 4))
    plt.hist(f2_r1_all, bins=25, alpha=0.6, label="Regime 1 (In-Range)")
    plt.hist(f2_r3_all, bins=25, alpha=0.6, label="Regime 3 (Out-of-Span OOD)")
    plt.xlabel("Factor 2 (sigma_hat_k^2)")
    plt.ylabel("Episodes")
    plt.title(f"Gate 1 Factor 2 OOD Separation (AUROC={f2_auroc:.3f})")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "gate1_ood_hist.png", dpi=150)
    plt.close()

    plt.figure(figsize=(6, 4))
    arms_cf = ["nominal", "cwm", "alpaca", "lememoire", "nig_cwm", "oracle"]
    means_cf = [float(np.mean(cf_all[a])) for a in arms_cf]
    plt.bar(arms_cf, means_cf)
    plt.ylabel("Counterfactual Latent MSE (Raw Space)")
    plt.title("Gate 2 Paired Counterfactual MSE (Regimes 1 & 2)")
    plt.xticks(rotation=20)
    plt.tight_layout()
    plt.savefig(out_dir / "gate2_cf_mse.png", dpi=150)
    plt.close()

    plt.figure(figsize=(7, 4))
    arms_cl = ["nominal", "cwm", "alpaca", "lememoire", "nig_cwm", "nig_cwm_2f", "oracle"]
    means_cl = [100.0 * float(_gather_g3(a).mean()) for a in arms_cl]
    plt.bar(arms_cl, means_cl)
    plt.ylabel("Success (%)")
    plt.title("Gate 3 First-Episode Closed-Loop Success (R1+R2+R4)")
    plt.xticks(rotation=25)
    plt.tight_layout()
    plt.savefig(out_dir / "gate3_closed_loop.png", dpi=150)
    plt.close()

    results = {
        "verdict": overall_verdict,
        "elapsed_seconds": time.time() - t0,
        "device": str(device),
        "param_counts": {
            "nig_cwm": sum(p.numel() for p in NIGCWMJEPAAdapter(wrapper).parameters()),
            "alpaca": sum(p.numel() for p in ALPaCAJEPAAdapter(wrapper).parameters()),
            "lememoire": sum(p.numel() for p in LeMemoireAdapter(wrapper).parameters()),
            "oracle": sum(p.numel() for p in OracleJEPAAdapter(wrapper).parameters()),
            "head_nig_cwm": sum(p.numel() for p in NIGCWMJEPAAdapter(wrapper).head_parameters()),
            "head_alpaca": sum(p.numel() for p in ALPaCAJEPAAdapter(wrapper).head_parameters()),
            "head_lememoire": sum(p.numel() for p in LeMemoireAdapter(wrapper).head_parameters()),
            "head_oracle": sum(p.numel() for p in OracleJEPAAdapter(wrapper).head_parameters()),
        },
        "nominal_diagnostics": nom_diag,
        "alpaca_r1_sanity": {
            "alpaca_r1_cl_mean": float(np.mean(alpaca_r1_cl)),
            "nominal_r1_cl_mean": float(np.mean(nominal_r1_cl)),
            "alpaca_r1_cf_mse": float(np.mean(cf_r1_all["alpaca"])),
            "nominal_r1_cf_mse": float(np.mean(cf_r1_all["nominal"])),
        },
        "gate0": gate0_summary,
        "gate1": {
            "f2_auroc_nig": f2_auroc,
            "f2_auroc_alpaca": f2_alp_auroc,
            "f1_auroc_nig": f1_auroc,
            "n_f1_pos": len(f1_pos_all),
            "n_f1_neg": len(f1_neg_all),
            "passed": gate1_pass,
        },
        "gate2": {
            "primary_space": "raw",
            "cf_mse_means": {a: float(np.mean(cf_all[a])) for a in arms_cf},
            "cf_mse_diag_means": {a: float(np.mean(cf_diag_all[a])) for a in arms_cf},
            "cf_mse_zca_means": {a: float(np.mean(cf_zca_all[a])) for a in arms_cf},
            "cf_mse_regime1_means": {a: float(np.mean(cf_r1_all[a])) for a in arms_cf},
            "cf_mse_regime2_means": {a: float(np.mean(cf_r2_all[a])) for a in arms_cf},
            "rel_reduction_vs_alpaca": cf_red_alp,
            "rel_reduction_vs_cwm": cf_red_cwm,
            "paired_diff_alpaca_minus_nig": paired_bootstrap_ci(cf_alp - cf_nig, n_boot=2000, seed=2),
            "paired_diff_cwm_minus_nig": paired_bootstrap_ci(cf_cwm - cf_nig, n_boot=2000, seed=3),
            "passed": gate2_pass,
        },
        "gate3": {
            "closed_loop_success_pct": {
                a: {reg: 100.0 * float(np.mean(cl_all[a][reg])) for reg in regime_specs}
                for a in arms_cl
            },
            "combined_r1_r2_r4_pct": {a: 100.0 * float(_gather_g3(a).mean()) for a in arms_cl},
            "paired_diff_nig2f_minus_lememoire_pp": ci_vs_mem,
            "paired_diff_nig2f_minus_alpaca_pp": ci_vs_alp,
            "paired_diff_nig2f_minus_nigstd_pp": paired_bootstrap_ci(100.0 * (g3_nig - g3_nig_std), n_boot=2000, seed=4),
            "passed": gate3_pass,
        },
        "per_seed": seed_records,
    }
    res_path = out_dir / "stage1_results.json"
    res_path.write_text(json.dumps(results, indent=2) + "\n")
    print("Stage 1 completed. Verdict:", overall_verdict, flush=True)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stage 1 frozen LeWM PushT kill test.")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--h5-zst", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    run_stage1(args.weights, args.config, args.h5_zst, args.out_dir)


if __name__ == "__main__":
    main()
