"""Native counterfactual-WM HandReach & Ball-in-Cup wrapper, disturbance regimes, CF & Retry suites."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch


@dataclass(frozen=True)
class TaskSpec:
    name: str
    dial_spec_name: str
    nominal_spec_name: str
    damping_spec_name: str
    primary_indices: tuple[int, ...]
    axes: tuple[int, ...]
    action_dim: int
    action_limit: float
    action_gain: float
    disturbance_scale: float
    native_steps_per_transition: int


TASK_SPECS: dict[str, TaskSpec] = {
    "hand": TaskSpec(
        name="hand",
        dial_spec_name="hand_affine100",
        nominal_spec_name="hand",
        damping_spec_name="hand_damping_n4",
        primary_indices=(0, 1),
        axes=(0, 1),
        action_dim=20,
        action_limit=0.45,
        action_gain=0.8504663230227396,
        disturbance_scale=0.6094797496324155,
        native_steps_per_transition=4,
    ),
    "cup": TaskSpec(
        name="cup",
        dial_spec_name="dial_cup_affine100",
        nominal_spec_name="cup",
        damping_spec_name="cup_damping_n4",
        primary_indices=(0, 1),
        axes=(0, 1),
        action_dim=2,
        action_limit=0.35,
        action_gain=1.0934567010292366,
        disturbance_scale=0.6094797496324155,
        native_steps_per_transition=16,
    ),
}


@dataclass(frozen=True)
class DisturbanceEvent:
    """Per-transition disturbance applied inside CWM native simulator."""

    eps: float = 0.0  # bounded scalar disturbance (or raw driver before saturation)
    lam: float = 0.0  # 0.0 = additive, 0.5 = mixed, 1.0 = pure multiplicative
    saturate: bool = False  # R2b nonlinear actuator saturation: 1.2 * tanh((a + eps)/1.2)
    kind: str = "affine"  # "none", "affine", "damping", "axis_swap"
    driver: float = 0.0


def apply_command_disturbance(
    action_scaled: np.ndarray,
    direction: np.ndarray,
    affine_ref: float,
    scale: float,
    event: DisturbanceEvent,
) -> np.ndarray:
    """Transform nominal command (already scaled by action_gain) under CWM affine / R2b / R3b fault."""
    a = np.asarray(action_scaled, dtype=np.float64).copy()
    if event.kind == "none" or (event.kind == "affine" and abs(event.eps) < 1e-12):
        return np.clip(a, -1.0, 1.0)

    if event.kind == "axis_swap":
        # Unseen 90-deg orthogonal swap/negation on active axes [0, 1]
        active = np.flatnonzero(np.abs(direction) > 0)
        if len(active) >= 2:
            i0, i1 = int(active[0]), int(active[1])
            v0, v1 = a[i0], a[i1]
            a[i0] = -v1
            a[i1] = v0
        return np.clip(a, -1.0, 1.0)

    if event.kind == "damping":
        return np.clip(a, -1.0, 1.0)

    # Affine interaction dial (CWM native) with optional R2b nonlinear saturation
    factor = (1.0 - float(event.lam)) + float(event.lam) * (a / max(affine_ref, 1e-6))
    if event.saturate:
        # Boosted pre-saturation drive + hard smooth tanh saturation in [-1, 1]
        pre = a + 1.35 * scale * float(np.clip(event.driver, -2.5, 2.5)) * direction * factor
        norm = 1.2 * np.tanh(pre / 1.2)
        return np.clip(norm, -1.0, 1.0)
    norm = a + scale * float(event.eps) * direction * factor
    if np.max(np.abs(norm)) > 1.0 + 1e-9:
        norm = np.clip(norm, -1.0, 1.0)
    return norm


class CWMDisturbedEnv:
    """Thin wrapper around galilai-group/counterfactual-WM's NativeSimulator preserving exact physics."""

    def __init__(self, task_name: str) -> None:
        from cwm import registry
        from cwm.sims import make

        self.task_spec = TASK_SPECS[task_name]
        spec = copy.deepcopy(registry.simulator(self.task_spec.dial_spec_name))
        self.sim = make(spec)
        # Ensure exact dial constants match TaskSpec
        self.sim.action_gain = self.task_spec.action_gain
        self.sim.scale = self.task_spec.disturbance_scale
        self.sim.affine_reference = self.task_spec.action_gain * self.task_spec.action_limit
        self.sim.steps = self.task_spec.native_steps_per_transition
        # Also prepare plant-damping metadata once for Regime 3a (x (1 +/- 0.9))
        axes = list(self.task_spec.axes)
        model = self.sim.env.physics.model.ptr if self.sim.family == "dmc" else self.sim.env.model
        self._plant_model = model
        self._plant_dofs = np.array([model.jnt_dofadr[model.actuator_trnid[a, 0]] for a in axes], dtype=np.int64)
        self._plant_signs = self.sim.direction[axes].copy()
        self._nominal_damping = model.dof_damping[self._plant_dofs].copy()

    @property
    def action_dim(self) -> int:
        return int(self.sim.action_dim)

    @property
    def action_limit(self) -> float:
        return float(self.sim.action_limit)

    @property
    def primary_indices(self) -> tuple[int, ...]:
        return self.task_spec.primary_indices

    def reset(self, seed: int) -> np.ndarray:
        return np.asarray(self.sim.reset(int(seed)), dtype=np.float64)

    def target_primary(self, state: np.ndarray) -> np.ndarray:
        return np.asarray(state, dtype=np.float64)[list(self.primary_indices)]

    def render(self) -> np.ndarray:
        return self.sim.render()

    def behavior_action(self, t: int, rng: np.random.Generator) -> np.ndarray:
        return np.asarray(self.sim.behavior_action(t, rng), dtype=np.float64)

    def fix_actions(self, action: np.ndarray) -> np.ndarray:
        return np.asarray(self.sim.fix_actions(np.asarray(action, dtype=np.float64)), dtype=np.float64)

    def step(self, action_cmd: np.ndarray, event: DisturbanceEvent) -> np.ndarray:
        """Advance one transition (native_steps_per_transition substeps) under DisturbanceEvent."""
        action_scaled = self.sim.action_gain * np.asarray(action_cmd, dtype=np.float64)
        env = self.sim.env if self.sim.family in {"dmc", "softgym"} else self.sim.episode_env
        for _ in range(self.sim.steps):
            if self.sim.done:
                continue
            if event.kind == "damping":
                self._plant_model.dof_damping[self._plant_dofs] = self._nominal_damping * np.maximum(
                    0.05, 1.0 + 0.9 * float(event.eps) * self._plant_signs
                )
            norm = apply_command_disturbance(
                action_scaled,
                self.sim.direction,
                self.sim.affine_reference,
                self.sim.scale,
                event,
            )
            actual = (self.sim.low + self.sim.high) / 2.0 + norm * (self.sim.high - self.sim.low) / 2.0
            try:
                res = env.step(actual)
            finally:
                if event.kind == "damping":
                    self._plant_model.dof_damping[self._plant_dofs] = self._nominal_damping
            if self.sim.family == "dmc":
                self.sim.last_ob, self.sim.done = res.observation, res.last()
            else:
                self.sim.last_ob = res[0]
                self.sim.done = bool(res[2] or res[3]) if len(res) == 5 else bool(res[2])
        return np.asarray(self.sim.state(), dtype=np.float64)

    def close(self) -> None:
        self.sim.close()


@torch.no_grad()
def encode_frames_dinov2s(encoder: Any, frames_uint8: np.ndarray, batch_size: int = 128) -> torch.Tensor:
    """Encode (N, H, W, 3) uint8 frames into float32 (N, 384) raw DINOv2-S CLS features on encoder's device."""
    from cwm import encoders as cwm_encoders

    dev = next(encoder.parameters()).device
    s = encoder.spec
    mean = torch.tensor(s["mean"], device=dev, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(s["std"], device=dev, dtype=torch.float32).view(1, 3, 1, 1)
    outs = []
    n = len(frames_uint8)
    for i in range(0, n, batch_size):
        x = torch.as_tensor(np.ascontiguousarray(frames_uint8[i : i + batch_size]), device=dev).permute(0, 3, 1, 2)
        x = (x.float() / 255.0 - mean) / std
        feat = cwm_encoders.features(encoder, x).half().float()
        outs.append(feat.cpu())
    return torch.cat(outs, dim=0)


def sample_training_event(rng: np.random.Generator, *, include_none: bool = True) -> DisturbanceEvent:
    """Draw persistent episode disturbance across CWM dial + R2b saturation (ZERO R3 faults!)."""
    p = float(rng.random())
    if include_none and p < 0.10:
        return DisturbanceEvent(eps=0.0, lam=0.0, saturate=False, kind="none", driver=0.0)
    driver = float(rng.standard_normal())
    eps = float(np.tanh(driver))
    lam = float(rng.choice([0.0, 0.5, 1.0]))
    sat = bool(rng.random() < 0.50)
    return DisturbanceEvent(eps=eps, lam=lam, saturate=sat, kind="affine", driver=driver)


def collect_unlabeled_episodes(
    env: CWMDisturbedEnv,
    encoder: Any,
    n_episodes: int,
    episode_len: int = 10,
    seed_base: int = 2800000000,
    *,
    include_none: bool = True,
    encode_chunk_eps: int = 256,
) -> dict[str, torch.Tensor]:
    """Collect multi-episode persistent (alpha=0) factual trajectories T=episode_len after 2 warm-up steps."""
    phys_list, act_list, c_list = [], [], []
    all_frames = []
    z_chunks = []
    for ep in range(n_episodes):
        ep_rng = np.random.default_rng(np.random.SeedSequence([seed_base, ep, 901]))
        ev = sample_training_event(ep_rng, include_none=include_none)
        state = env.reset(seed_base + ep)
        # 2 warm-up steps under same episode disturbance so episodes match CWM anchor state support
        for t in range(2):
            a_w = env.behavior_action(t, ep_rng)
            state = env.step(a_w, ev)
        ep_frames = [env.render()]
        ep_phys = [env.target_primary(state)]
        ep_acts = []
        for t in range(episode_len):
            if ep_rng.random() < 0.55:
                act = env.fix_actions(ep_rng.uniform(-env.action_limit, env.action_limit, env.action_dim))
            else:
                act = env.behavior_action(t, ep_rng)
            state = env.step(act, ev)
            ep_acts.append(act.astype(np.float32))
            ep_phys.append(env.target_primary(state).astype(np.float32))
            ep_frames.append(env.render())
        all_frames.append(np.stack(ep_frames, axis=0))
        phys_list.append(np.stack(ep_phys, axis=0))
        act_list.append(np.stack(ep_acts, axis=0))
        c_list.append(np.array([ev.eps, ev.lam, 1.0 if ev.saturate else 0.0], dtype=np.float32))

        if len(all_frames) >= encode_chunk_eps or ep == n_episodes - 1:
            frames_cat = np.concatenate(all_frames, axis=0)
            z_chunks.append(encode_frames_dinov2s(encoder, frames_cat, batch_size=128))
            all_frames.clear()

    z_flat = torch.cat(z_chunks, dim=0)
    z_all = z_flat.reshape(n_episodes, episode_len + 1, -1)
    return {
        "z": z_all,
        "actions": torch.from_numpy(np.stack(act_list, axis=0)),
        "physical": torch.from_numpy(np.stack(phys_list, axis=0)),
        "c_true": torch.from_numpy(np.stack(c_list, axis=0)),
    }


def make_regime_event(rng: np.random.Generator, regime: str, step_idx: int = 0) -> DisturbanceEvent:
    """Deterministic regime event generator for Gate 0-3 evaluation."""
    if regime == "r0_none":
        return DisturbanceEvent(eps=0.0, lam=0.0, saturate=False, kind="none", driver=0.0)
    driver = float(rng.standard_normal())
    eps = float(np.tanh(driver))
    if regime == "r1_lam0":
        return DisturbanceEvent(eps=eps, lam=0.0, saturate=False, kind="affine", driver=driver)
    if regime == "r1_lam05":
        return DisturbanceEvent(eps=eps, lam=0.5, saturate=False, kind="affine", driver=driver)
    if regime == "r2a_lam1":
        return DisturbanceEvent(eps=eps, lam=1.0, saturate=False, kind="affine", driver=driver)
    if regime == "r2b_sat":
        # Push driver slightly harder on saturation evaluations while bounding [-2.5, 2.5]
        drv = float(np.clip(driver * 1.4, -2.5, 2.5))
        return DisturbanceEvent(eps=float(np.tanh(drv)), lam=1.0, saturate=True, kind="affine", driver=drv)
    if regime == "r3_damping":
        return DisturbanceEvent(eps=eps, lam=0.0, saturate=False, kind="damping", driver=driver)
    if regime == "r3_axis_swap":
        return DisturbanceEvent(eps=0.0, lam=0.0, saturate=False, kind="axis_swap", driver=0.0)
    if regime == "r4_midflip":
        # Event flips sign at step_idx >= 3 (supplied cleanly via caller passing base event)
        return DisturbanceEvent(eps=eps, lam=1.0, saturate=False, kind="affine", driver=driver)
    raise ValueError(f"Unknown CWM bench regime: {regime}")


def collect_cf_population(
    env: CWMDisturbedEnv,
    encoder: Any,
    regime: str,
    *,
    n_parents: int = 48,
    n_draws: int = 4,
    n_queries: int = 4,
    ctx_steps: tuple[int, ...] = (1, 3, 5),
    seed_base: int = 3009300000,
) -> dict[str, Any]:
    """Build multi-step persistent paired counterfactual cohort with undisturbed shared parent anchor."""
    max_k = max(ctx_steps)
    a_dim = env.action_dim
    p_dim = len(env.primary_indices)

    ctx_actions = np.zeros((n_parents, n_draws, max_k, a_dim), dtype=np.float32)
    query_actions = np.zeros((n_parents, n_draws, len(ctx_steps), n_queries, a_dim), dtype=np.float32)
    query_phys = np.zeros((n_parents, n_draws, len(ctx_steps), n_queries, p_dim), dtype=np.float32)
    c_true = np.zeros((n_parents, n_draws, 3), dtype=np.float32)

    anchor_frames = []
    prior_src_frames = []
    prior_dst_frames = []
    qry_frames = []

    for i in range(n_parents):
        p_rng = np.random.default_rng(np.random.SeedSequence([seed_base, i, 317]))
        q_rng = np.random.default_rng(np.random.SeedSequence([seed_base, i, 337]))
        d_rng = np.random.default_rng(np.random.SeedSequence([seed_base, i, 357]))
        ep_seed = seed_base + i

        # Shared undisturbed prefix per parent (matching cwm/sims/population.py)
        warm_acts = []
        env.reset(ep_seed)
        for t in range(2):
            wa = env.behavior_action(t, p_rng)
            warm_acts.append(wa)
            env.step(wa, DisturbanceEvent())
        anchor_frames.append(env.render())

        q_acts_i = np.zeros((n_queries, a_dim), dtype=np.float32)
        for q in range(n_queries):
            q_acts_i[q] = env.fix_actions(q_rng.uniform(-env.action_limit, env.action_limit, a_dim)).astype(np.float32)

        for j in range(n_draws):
            ev_base = make_regime_event(d_rng, regime)
            c_true[i, j] = np.array([ev_base.eps, ev_base.lam, 1.0 if ev_base.saturate else 0.0], dtype=np.float32)
            draw_rng = np.random.default_rng(np.random.SeedSequence([seed_base, i, j, 401]))

            if max_k > 1:
                ev_prior = (
                    DisturbanceEvent(
                        eps=-ev_base.eps,
                        lam=ev_base.lam,
                        saturate=ev_base.saturate,
                        kind=ev_base.kind,
                        driver=-ev_base.driver,
                    )
                    if regime == "r4_midflip"
                    else ev_base
                )
                ep_seed_ctx = seed_base + 500_000 + i * n_draws + j
                env.reset(ep_seed_ctx)
                for tw in range(2):
                    env.step(env.behavior_action(tw, draw_rng), DisturbanceEvent())
                for t in range(max_k - 1):
                    prior_src_frames.append(env.render())
                    if draw_rng.random() < 0.65:
                        act = env.fix_actions(draw_rng.uniform(-env.action_limit, env.action_limit, a_dim)).astype(np.float32)
                    else:
                        act = env.behavior_action(t % 2, draw_rng).astype(np.float32)
                    ctx_actions[i, j, t] = act
                    env.step(act, ev_prior)
                    prior_dst_frames.append(env.render())

            ctx_actions[i, j, max_k - 1] = q_acts_i[0]
            q_phys_ij = np.zeros((n_queries, p_dim), dtype=np.float32)
            for q in range(n_queries):
                env.reset(ep_seed)
                for wa in warm_acts:
                    env.step(wa, DisturbanceEvent())
                st_q = env.step(q_acts_i[q], ev_base)
                q_phys_ij[q] = env.target_primary(st_q)
                qry_frames.append(env.render())
            for c_idx in range(len(ctx_steps)):
                query_actions[i, j, c_idx] = q_acts_i
                query_phys[i, j, c_idx] = q_phys_ij

    anchor_z = encode_frames_dinov2s(encoder, np.stack(anchor_frames, axis=0), batch_size=128)
    d = anchor_z.shape[-1]
    ctx_z_src = torch.zeros(n_parents, n_draws, max_k, d, dtype=torch.float32)
    ctx_z_dst = torch.zeros(n_parents, n_draws, max_k, d, dtype=torch.float32)
    ctx_z_src[:, :, max_k - 1] = anchor_z.unsqueeze(1).expand(n_parents, n_draws, d)
    if max_k > 1:
        ps_z = encode_frames_dinov2s(encoder, np.stack(prior_src_frames, axis=0), batch_size=128).reshape(
            n_parents, n_draws, max_k - 1, d
        )
        pd_z = encode_frames_dinov2s(encoder, np.stack(prior_dst_frames, axis=0), batch_size=128).reshape(
            n_parents, n_draws, max_k - 1, d
        )
        ctx_z_src[:, :, : max_k - 1] = ps_z
        ctx_z_dst[:, :, : max_k - 1] = pd_z

    qry_z_base = encode_frames_dinov2s(encoder, np.stack(qry_frames, axis=0), batch_size=128).reshape(
        n_parents, n_draws, n_queries, d
    )
    ctx_z_dst[:, :, max_k - 1] = qry_z_base[:, :, 0]
    query_z = qry_z_base.unsqueeze(2).expand(n_parents, n_draws, len(ctx_steps), n_queries, d).clone()

    w_rng = np.random.default_rng(seed_base + 517)
    weights = w_rng.multinomial(n_parents, np.full(n_parents, 1.0 / n_parents), size=512).astype(np.float64)
    return {
        "regime": regime,
        "ctx_steps": list(ctx_steps),
        "ctx_z_src": ctx_z_src,
        "ctx_z_dst": ctx_z_dst,
        "ctx_actions": torch.from_numpy(ctx_actions),
        "query_z": query_z,
        "query_actions": torch.from_numpy(query_actions),
        "query_phys": torch.from_numpy(query_phys),
        "c_true": torch.from_numpy(c_true),
        "weights": weights,
    }


def collect_r3_episodes(
    env: CWMDisturbedEnv,
    encoder: Any,
    n_episodes: int = 80,
    episode_len: int = 10,
    seed_base: int = 3010110000,
) -> dict[str, Any]:
    """Collect held-out unseen Regime 3 OOD episodes (50% joint_damping, 50% axis_swap) with 0 training exposure."""
    frames_all, acts_all, kinds = [], [], []
    for ep in range(n_episodes):
        rng = np.random.default_rng(np.random.SeedSequence([seed_base, ep, 613]))
        reg = "r3_damping" if (ep % 2 == 0) else "r3_axis_swap"
        ev = make_regime_event(rng, reg)
        env.reset(seed_base + ep)
        for t in range(2):
            env.step(env.behavior_action(t, rng), ev)
        ep_f = [env.render()]
        ep_a = []
        for t in range(episode_len):
            a = env.fix_actions(rng.uniform(-env.action_limit, env.action_limit, env.action_dim))
            env.step(a, ev)
            ep_a.append(a.astype(np.float32))
            ep_f.append(env.render())
        frames_all.append(np.stack(ep_f, axis=0))
        acts_all.append(np.stack(ep_a, axis=0))
        kinds.append(reg)
    z_all = encode_frames_dinov2s(encoder, np.concatenate(frames_all, axis=0), batch_size=128).reshape(
        n_episodes, episode_len + 1, -1
    )
    return {"z": z_all, "actions": torch.from_numpy(np.stack(acts_all, axis=0)), "kinds": kinds}


def collect_f1_calibration_population(
    env: CWMDisturbedEnv,
    encoder: Any,
    *,
    n_episodes: int = 64,
    seed_base: int = 3099000000,
) -> dict[str, Any]:
    """Build unprobed small-action vs probed large-action prefix pairs at lam=1.0 with ground-truth |d pi/d eps|."""
    ctx_k = 3
    a_dim = env.action_dim
    lim = env.action_limit
    active = np.flatnonzero(np.abs(env.sim.direction) > 0)

    frames_list = []
    ctx_acts = np.zeros((n_episodes, ctx_k, a_dim), dtype=np.float32)
    qry_acts = np.zeros((n_episodes, a_dim), dtype=np.float32)
    sim_sens = np.zeros(n_episodes, dtype=np.float32)
    is_unprobed_prefix = np.zeros(n_episodes, dtype=bool)
    is_large_query = np.zeros(n_episodes, dtype=bool)

    for ep in range(n_episodes):
        rng = np.random.default_rng(np.random.SeedSequence([seed_base, ep, 701]))
        ev = make_regime_event(rng, "r2a_lam1")
        unprobed = (ep % 2 == 0)
        large_q = ((ep // 2) % 2 == 0)
        is_unprobed_prefix[ep] = unprobed
        is_large_query[ep] = large_q

        env.reset(seed_base + ep)
        warm = []
        for t in range(2):
            wa = env.behavior_action(t, rng)
            if unprobed:
                wa[active] *= 0.15  # zero/tiny probing on disturbed axes
            warm.append(wa)
            env.step(wa, ev)

        ep_frames = [env.render()]
        for t in range(ctx_k):
            if unprobed:
                a = env.fix_actions(rng.uniform(-0.18 * lim, 0.18 * lim, a_dim))
            else:
                a = env.fix_actions(rng.uniform(-lim, lim, a_dim))
                for ax in active:
                    a[ax] = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.75 * lim, 0.98 * lim))
            ctx_acts[ep, t] = a.astype(np.float32)
            env.step(a, ev)
            ep_frames.append(env.render())
        frames_list.append(np.stack(ep_frames, axis=0))

        qa = env.fix_actions(rng.uniform(-0.12 * lim, 0.12 * lim, a_dim))
        if large_q:
            for idx_ax, ax in enumerate(active):
                sign = -1.0 if (idx_ax % 2 == 0) else 1.0
                qa[ax] = float(sign * rng.uniform(0.80 * lim, 0.98 * lim))
        qry_acts[ep] = qa.astype(np.float32)

        # Compute exact ground-truth finite-difference sensitivity ||d pi(s') / d eps||
        outcomes_fd = []
        for delta_e in (-0.15, 0.15):
            env.reset(seed_base + ep)
            for wa in warm:
                env.step(wa, ev)
            for t in range(ctx_k):
                env.step(ctx_acts[ep, t], ev)
            ev_p = DisturbanceEvent(eps=float(np.clip(ev.eps + delta_e, -0.99, 0.99)), lam=1.0, saturate=False, kind="affine")
            st_p = env.step(qa, ev_p)
            outcomes_fd.append(env.target_primary(st_p))
        sim_sens[ep] = float(np.linalg.norm(outcomes_fd[1] - outcomes_fd[0]) / 0.30)

    ctx_z = encode_frames_dinov2s(encoder, np.concatenate(frames_list, axis=0), batch_size=128).reshape(
        n_episodes, ctx_k + 1, -1
    )
    return {
        "ctx_z": ctx_z,
        "ctx_actions": torch.from_numpy(ctx_acts),
        "qry_actions": torch.from_numpy(qry_acts),
        "sim_sens": sim_sens,
        "unprobed_prefix": is_unprobed_prefix,
        "large_query": is_large_query,
    }


def compute_coordinate_sigma(env: CWMDisturbedEnv, seed_base: int = 3109000999, n_eps: int = 64) -> np.ndarray:
    """Estimate factual primary coordinate std for Same-Event Retry standardized RMS error."""
    ys = []
    for ep in range(n_eps):
        rng = np.random.default_rng(np.random.SeedSequence([seed_base, ep, 111]))
        ev = sample_training_event(rng)
        env.reset(seed_base + ep)
        for t in range(2):
            env.step(env.behavior_action(t, rng), ev)
        a = env.fix_actions(rng.uniform(-env.action_limit, env.action_limit, env.action_dim))
        st = env.step(a, ev)
        ys.append(env.target_primary(st))
    return np.maximum(np.std(np.stack(ys, axis=0), axis=0), 1e-4).astype(np.float32)


@torch.no_grad()
def _cem_plan_retry(
    arm: str,
    adapter: Any,
    f_nom: Any,
    readout: Any,
    state_obj: Any,
    z_start: torch.Tensor,
    goal_t: torch.Tensor,
    sigma_t: torch.Tensor,
    action_dim: int,
    action_limit: float,
    generator: torch.Generator,
    *,
    population: int = 256,
    elites: int = 32,
    iterations: int = 4,
    tau_ood: float | None = None,
    alpha_f1: float = 0.0,
    last_obs: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> np.ndarray:
    """Exact CWM replan.json CEM planner with residual readout anchoring on retry attempts >= 2."""
    device = z_start.device
    z_rep = z_start.unsqueeze(0).expand(population, -1)

    # Check Factor 2 OOD abstention for nig_cwm_2f -> fall back safely to unanchored nominal f_nom
    use_nom_only = False
    if arm == "nig_cwm_2f" and tau_ood is not None and state_obj is not None:
        f2 = float((state_obj.s / (state_obj.nu - 2.0).clamp(min=1e-3)).item())
        if f2 > tau_ood:
            use_nom_only = True

    def _predict_pi_single_or_batch(
        z_in: torch.Tensor, a_in: torch.Tensor, *, need_f1: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        bs = a_in.shape[0]
        if arm == "blind" or use_nom_only:
            return readout(f_nom(z_in, a_in)), None
        if arm == "cwm":
            return readout(f_nom(z_in, a_in)), None
        if arm == "lememoire":
            return readout(adapter.predict_next(z_in, a_in, state_obj.expand(bs, -1))), None
        if arm == "oracle":
            return readout(adapter.predict_next(z_in, a_in, state_obj.expand(bs, -1))), None
        if arm == "alpaca":
            st_b = type(state_obj)(
                u_hat=state_obj.u_hat.expand(bs, -1),
                h=state_obj.h.expand(bs, -1),
                Lambda=state_obj.Lambda.expand(bs, -1, -1),
            )
            z_cf, _, _ = adapter.counterfactual_certificate(st_b, z_in, a_in, compute_f1=False)
            return readout(z_cf), None
        if arm in ("nig_cwm", "nig_cwm_2f"):
            st_b = type(state_obj)(
                u_hat=state_obj.u_hat.expand(bs, -1),
                h=state_obj.h.expand(bs, -1),
                Lambda=state_obj.Lambda.expand(bs, -1, -1),
                nu=state_obj.nu.expand(bs),
                s=state_obj.s.expand(bs),
            )
            z_cf, f1, _ = adapter.counterfactual_certificate(st_b, z_in, a_in, compute_f1=need_f1)
            return readout(z_cf), f1
        raise ValueError(f"Unknown Retry arm: {arm}")

    anchor_offset = torch.zeros(1, goal_t.shape[-1], device=device, dtype=z_start.dtype)
    if (last_obs is not None) and (not use_nom_only) and (arm != "blind"):
        cmd_prev_t, z_out_prev_t = last_obs
        pi_obs_prev = readout(z_out_prev_t.unsqueeze(0))
        pi_pred_prev, _ = _predict_pi_single_or_batch(z_start.unsqueeze(0), cmd_prev_t, need_f1=False)
        anchor_offset = pi_obs_prev - pi_pred_prev

    def _eval_candidates(cand: torch.Tensor) -> torch.Tensor:
        need_f1 = (arm == "nig_cwm_2f") and (not use_nom_only) and (alpha_f1 > 0.0)
        pred_pi, f1 = _predict_pi_single_or_batch(z_rep, cand, need_f1=need_f1)
        pred_pi = pred_pi + anchor_offset
        cost = (((pred_pi - goal_t) / sigma_t) ** 2).sum(-1)
        if need_f1 and (f1 is not None):
            cost = cost + alpha_f1 * f1.clamp(max=20.0)
        return cost

    best_cost, best = float("inf"), None
    mean, std = None, None
    for it in range(iterations):
        if it == 0:
            cand = (torch.rand(population, action_dim, generator=generator, device=device) * 2.0 - 1.0) * action_limit
        else:
            cand = (mean + std * torch.randn(population, action_dim, generator=generator, device=device)).clamp(
                -action_limit, action_limit
            )
        cost = _eval_candidates(cand)
        order = torch.argsort(cost)
        if float(cost[order[0]].item()) < best_cost:
            best_cost = float(cost[order[0]].item())
            best = cand[order[0]].clone()
        top = cand[order[:elites]]
        mean = top.mean(0)
        std = top.std(0).clamp_min(0.01 * action_limit)
    assert best is not None
    return best.cpu().numpy().astype(np.float64)


def evaluate_same_event_retry(
    env: CWMDisturbedEnv,
    encoder: Any,
    f_nom: Any,
    readout: Any,
    arms_adapters: dict[str, Any],
    sigma: np.ndarray,
    *,
    condition: str,
    n_episodes: int = 80,
    retry_attempts: int = 3,
    tolerance: float = 0.2,
    seed_base: int = 3109000000,
    tau_ood: float | None = None,
    alpha_f1: float = 0.05,
) -> dict[str, dict[str, Any]]:
    """Run paired Same-Event Retry (CWM Table 16 protocol) across all arms under condition in {none, r2_persistent, r4_fresh}."""
    device = next(f_nom.parameters()).device
    sigma_t = torch.as_tensor(sigma, dtype=torch.float32, device=device)
    a_dim = env.action_dim
    lim = env.action_limit
    cond_offset = {"none": 1000, "r2_persistent": 2000, "r4_fresh": 3000}[condition]

    per_arm_dists: dict[str, list[list[float]]] = {a: [] for a in arms_adapters}
    for ep in range(n_episodes):
        ep_seed = seed_base + cond_offset + ep
        ep_rng = np.random.default_rng(np.random.SeedSequence([seed_base, cond_offset, ep, 15]))
        goal_cmd = env.fix_actions(ep_rng.uniform(-lim, lim, a_dim))

        ev_warm = DisturbanceEvent()
        if condition == "none":
            ev_attempts = [DisturbanceEvent() for _ in range(retry_attempts)]
            goal_ev = DisturbanceEvent()
        elif condition == "r2_persistent":
            ev_p = make_regime_event(ep_rng, "r2b_sat" if (ep % 2 == 1) else "r2a_lam1")
            goal_ev = ev_p
            ev_attempts = [ev_p for _ in range(retry_attempts)]
        elif condition == "r4_fresh":
            ev_attempts = [
                make_regime_event(np.random.default_rng(np.random.SeedSequence([seed_base, ep, k, 99])), "r2a_lam1")
                for k in range(retry_attempts)
            ]
            # Goal corresponds to Attempt 3 nominal or resampled world
            goal_ev = DisturbanceEvent()
        else:
            raise ValueError(condition)

        # Sample deterministic warm-up prefix and compute exact reachable goal from s_start
        env.reset(ep_seed)
        warm_acts = []
        for t in range(2):
            wa = env.behavior_action(t, ep_rng)
            warm_acts.append(wa)
            env.step(wa, ev_warm)
        z_start = encode_frames_dinov2s(encoder, env.render()[None], batch_size=1)[0].to(device)
        goal_state = env.step(goal_cmd, goal_ev)
        goal_p = env.target_primary(goal_state)
        goal_t = torch.as_tensor(goal_p, dtype=torch.float32, device=device)

        for arm_name, adp in arms_adapters.items():
            if arm_name == "cwm":
                state_obj: Any = torch.zeros(1, len(sigma), device=device)
            elif arm_name == "lememoire":
                mem_rows = torch.zeros(1, 0, 3 * f_nom.z_dim + a_dim, device=device)
                mem_mask = torch.zeros(1, 0, dtype=torch.bool, device=device)
                state_obj = adp.read_memory(None, None)
            elif arm_name in ("alpaca", "nig_cwm", "nig_cwm_2f"):
                state_obj = adp.init_state(1, device, torch.float32)
            elif arm_name == "oracle":
                ev_o = ev_attempts[0]
                state_obj = torch.tensor([[ev_o.eps, ev_o.lam, 1.0 if ev_o.saturate else 0.0]], dtype=torch.float32, device=device)
            else:
                state_obj = None

            arm_d = []
            last_obs: tuple[torch.Tensor, torch.Tensor] | None = None
            for k in range(retry_attempts):
                env.reset(ep_seed)
                for wa in warm_acts:
                    env.step(wa, ev_warm)
                if condition == "r4_fresh" and arm_name == "oracle":
                    eo = ev_attempts[k]
                    state_obj = torch.tensor([[eo.eps, eo.lam, 1.0 if eo.saturate else 0.0]], dtype=torch.float32, device=device)
                gen = torch.Generator(device=device).manual_seed(ep_seed * 131 + 104729 * (k + 1))
                cmd = _cem_plan_retry(
                    arm_name,
                    adp,
                    f_nom,
                    readout,
                    state_obj,
                    z_start,
                    goal_t,
                    sigma_t,
                    a_dim,
                    lim,
                    gen,
                    tau_ood=tau_ood,
                    alpha_f1=alpha_f1,
                    last_obs=last_obs,
                )
                y_state = env.step(cmd, ev_attempts[k])
                y_p = env.target_primary(y_state)
                dist = float(np.sqrt(np.mean(((y_p - goal_p) / sigma) ** 2)))
                arm_d.append(dist)

                # Observe transition (z_start, cmd, z_out) for retry attempts k+1
                if k + 1 < retry_attempts:
                    z_out = encode_frames_dinov2s(encoder, env.render()[None], batch_size=1)[0].to(device)
                    cmd_t = torch.as_tensor(cmd, dtype=torch.float32, device=device).unsqueeze(0)
                    last_obs = (cmd_t, z_out)
                    z_st_b = z_start.unsqueeze(0)
                    z_out_b = z_out.unsqueeze(0)
                    with torch.no_grad():
                        z_nom_pred = f_nom(z_st_b, cmd_t)
                    if arm_name == "cwm":
                        state_obj = readout(z_out_b) - readout(z_nom_pred)
                    elif arm_name == "lememoire":
                        with torch.no_grad():
                            row = adp.build_rows(z_st_b, cmd_t, z_out_b, z_nom_pred).unsqueeze(1)
                            mem_rows = torch.cat([mem_rows, row], dim=1)
                            mem_mask = torch.ones(1, mem_rows.shape[1], dtype=torch.bool, device=device)
                            state_obj = adp.read_memory(mem_rows, mem_mask)
                    elif arm_name == "alpaca":
                        with torch.no_grad():
                            state_obj, _ = adp.step(state_obj, z_st_b, cmd_t, z_nom_pred, z_out_b)
                    elif arm_name in ("nig_cwm", "nig_cwm_2f"):
                        with torch.no_grad():
                            state_obj, _, _ = adp.step(state_obj, z_st_b, cmd_t, z_nom_pred, z_out_b)

            per_arm_dists[arm_name].append(arm_d)

    summary = {}
    for arm_name, d_list in per_arm_dists.items():
        arr = np.asarray(d_list, dtype=np.float64)  # (N, retry_attempts)
        succ_arr = (arr < tolerance).astype(np.float64)
        summary[arm_name] = {
            "attempt_success_pct": (100.0 * succ_arr.mean(axis=0)).tolist(),
            "attempt3_success_pct": float(100.0 * succ_arr[:, -1].mean()),
            "attempt3_per_ep_success": succ_arr[:, -1].tolist(),
            "attempt_mean_dist": arr.mean(axis=0).tolist(),
        }
    return summary
