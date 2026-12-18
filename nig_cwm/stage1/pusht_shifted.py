"""Shifted headless PushT physics simulator wrapper for Stage 1 surgical regimes."""

from __future__ import annotations

import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class PhysicsConfig:
    """Hidden episode physics parameters (never exposed to non-oracle methods)."""

    gain_x: float = 1.0
    gain_y: float = 1.0
    mass_scale: float = 1.0
    cog_x: float = 0.0
    block_friction: float = 0.0
    dynamic_drag: float = 0.0
    stick_threshold: float = 0.0  # static stiction speed threshold (normalized 0..0.6 -> * 150 px/s)
    wall_axis: str = "none"  # "none", "x_max", "x_min", "y_max", "y_min"
    wall_pos: float = 0.0
    action_remap: str = "none"  # "none", "swap", "delay1"

    def to_oracle_vector(self) -> np.ndarray:
        """Numeric vector for privileged Oracle comparator only."""
        axis_code = {"none": 0.0, "x_max": 1.0, "x_min": -1.0, "y_max": 2.0, "y_min": -2.0}[self.wall_axis]
        wall_norm = (self.wall_pos - 256.0) / 150.0 if self.wall_axis != "none" else 0.0
        return np.array(
            [
                self.gain_x - 1.0,
                self.gain_y - 1.0,
                self.mass_scale - 1.0,
                self.cog_x / 25.0,
                self.block_friction,
                self.dynamic_drag,
                self.stick_threshold,
                axis_code,
                wall_norm,
            ],
            dtype=np.float32,
        )


def sample_physics(rng: np.random.Generator, regime: str) -> tuple[PhysicsConfig, PhysicsConfig | None]:
    """Sample (initial_physics, mid_switch_physics) for training or evaluation regimes."""
    if regime == "nominal":
        return PhysicsConfig(), None

    if regime == "train":
        # Multi-world training distribution covering mass/friction/gain/drag + stick-slip + hidden wall
        # kind: 0 = mult/contact only, 1 = stick-slip only, 2 = hidden wall only, 3 = BOTH stick-slip + wall (R2 support)
        kind = int(rng.integers(0, 4))
        gain_x = float(rng.uniform(0.50, 1.65))
        gain_y = float(rng.uniform(0.50, 1.65))
        mass_scale = float(rng.uniform(0.5, 2.5))
        cog_x = float(rng.uniform(-22.0, 22.0))
        friction = float(rng.uniform(0.0, 1.6))
        drag = float(rng.uniform(0.0, 3.0))
        stick = float(rng.uniform(0.15, 0.60)) if kind in (1, 3) else 0.0
        if kind in (2, 3):
            wall_axis = str(rng.choice(["x_max", "x_min", "y_max", "y_min"]))
            wall_pos = float(rng.uniform(270.0, 360.0)) if wall_axis.endswith("max") else float(rng.uniform(150.0, 240.0))
        else:
            wall_axis, wall_pos = "none", 0.0
        return (
            PhysicsConfig(
                gain_x=gain_x,
                gain_y=gain_y,
                mass_scale=mass_scale,
                cog_x=cog_x,
                block_friction=friction,
                dynamic_drag=drag,
                stick_threshold=stick,
                wall_axis=wall_axis,
                wall_pos=wall_pos,
            ),
            None,
        )

    if regime == "regime1_mult":
        # Pure multiplicative / smooth contact shifts (held-out combos, zero stick-slip / wall)
        return (
            PhysicsConfig(
                gain_x=float(rng.choice([0.55, 0.65, 1.45, 1.60])),
                gain_y=float(rng.choice([0.55, 0.65, 1.45, 1.60])),
                mass_scale=float(rng.uniform(0.6, 2.4)),
                cog_x=float(rng.uniform(-20.0, 20.0)),
                block_friction=float(rng.uniform(0.15, 1.5)),
                dynamic_drag=float(rng.uniform(0.5, 2.5)),
            ),
            None,
        )

    if regime == "regime2_switch":
        # Held-out switching boundaries: stick-slip stiction + invisible boundary wall
        wall_axis = str(rng.choice(["x_max", "x_min", "y_max", "y_min"]))
        wall_pos = float(rng.uniform(275.0, 345.0)) if wall_axis.endswith("max") else float(rng.uniform(165.0, 235.0))
        return (
            PhysicsConfig(
                gain_x=float(rng.uniform(0.75, 1.35)),
                gain_y=float(rng.uniform(0.75, 1.35)),
                mass_scale=float(rng.uniform(0.7, 1.8)),
                cog_x=float(rng.uniform(-15.0, 15.0)),
                block_friction=float(rng.uniform(0.0, 1.2)),
                stick_threshold=float(rng.uniform(0.28, 0.58)),
                wall_axis=wall_axis,
                wall_pos=wall_pos,
            ),
            None,
        )

    if regime == "regime3_ood":
        remap = str(rng.choice(["swap", "delay1"]))
        return (
            PhysicsConfig(
                gain_x=float(rng.uniform(0.85, 1.2)),
                gain_y=float(rng.uniform(0.85, 1.2)),
                action_remap=remap,
            ),
            None,
        )

    if regime == "regime4_midswitch":
        p1 = PhysicsConfig(
            gain_x=float(rng.uniform(0.60, 0.85)),
            gain_y=float(rng.uniform(1.20, 1.50)),
            mass_scale=float(rng.uniform(0.6, 1.3)),
            cog_x=-18.0,
            stick_threshold=0.15,
        )
        p2 = PhysicsConfig(
            gain_x=float(rng.uniform(1.25, 1.55)),
            gain_y=float(rng.uniform(0.55, 0.80)),
            mass_scale=float(rng.uniform(1.4, 2.3)),
            cog_x=18.0,
            stick_threshold=0.45,
        )
        return p1, p2

    raise ValueError(f"Unknown regime: {regime}")


class ShiftedPushTEnv:
    """Headless PushT wrapper supporting episode physics shifts and counterfactual snapshots."""

    def __init__(self, resolution: int = 224, action_block: int = 5, with_target: bool = True) -> None:
        from pymunk.vec2d import Vec2d
        from stable_worldmodel.envs.pusht.env import PushT

        self._Vec2d = Vec2d
        self.env = PushT(resolution=resolution, render_mode="rgb_array", relative=True, with_target=with_target)
        self.action_block = int(action_block)
        self.physics = PhysicsConfig()
        self._prev_raw_action = np.zeros(2, dtype=np.float32)

    def reset(
        self,
        *,
        seed: int,
        physics: PhysicsConfig | None = None,
        state: np.ndarray | None = None,
        goal_state: np.ndarray | None = None,
    ) -> tuple[dict[str, Any], np.ndarray]:
        self.physics = physics or PhysicsConfig()
        self._prev_raw_action = np.zeros(2, dtype=np.float32)
        options: dict[str, Any] = {}
        if state is not None:
            options["state"] = np.asarray(state, dtype=np.float64)
        if goal_state is not None:
            options["goal_state"] = np.asarray(goal_state, dtype=np.float64)
        obs, info = self.env.reset(seed=seed, options=options or None)
        self._apply_physics_to_bodies()
        obs["state"] = self.env._get_obs()
        obs["proprio"] = np.concatenate((obs["state"][:2], obs["state"][-2:]))
        rgb = self.render()
        return {"obs": obs, "info": info, "goal_rgb": self.env._goal.copy()}, rgb

    def set_physics(self, physics: PhysicsConfig) -> None:
        self.physics = physics
        self._apply_physics_to_bodies()

    def _apply_physics_to_bodies(self) -> None:
        p = self.physics
        if abs(p.mass_scale - 1.0) > 1e-6:
            base_mass = 1.0
            new_mass = base_mass * p.mass_scale
            ratio = new_mass / max(self.env.block.mass, 1e-6)
            self.env.block.mass = new_mass
            self.env.block.moment = self.env.block.moment * ratio
        if abs(p.cog_x) > 1e-6:
            self.env.block.center_of_gravity = (p.cog_x, 45.0)
        for shape in self.env.block.shapes:
            shape.friction = p.block_friction
        for shape in self.env.agent.shapes:
            shape.friction = p.block_friction

    def _enforce_hidden_wall_and_stick_slip(self) -> None:
        p = self.physics
        blk = self.env.block
        if p.dynamic_drag > 0.0:
            decay = float(np.exp(-p.dynamic_drag * self.env.dt))
            blk.velocity = blk.velocity * decay
            blk.angular_velocity = blk.angular_velocity * decay

        if p.stick_threshold > 0.0:
            thresh_speed = p.stick_threshold * 150.0
            if blk.velocity.length < thresh_speed:
                blk.velocity = self._Vec2d(0.0, 0.0)
                blk.angular_velocity = 0.0

        if p.wall_axis != "none":
            bx, by = float(blk.position.x), float(blk.position.y)
            vx, vy = float(blk.velocity.x), float(blk.velocity.y)
            if p.wall_axis == "x_max" and bx > p.wall_pos:
                bx, vx = p.wall_pos, min(vx, 0.0)
            elif p.wall_axis == "x_min" and bx < p.wall_pos:
                bx, vx = p.wall_pos, max(vx, 0.0)
            elif p.wall_axis == "y_max" and by > p.wall_pos:
                by, vy = p.wall_pos, min(vy, 0.0)
            elif p.wall_axis == "y_min" and by < p.wall_pos:
                by, vy = p.wall_pos, max(vy, 0.0)
            blk.position = (bx, by)
            blk.velocity = self._Vec2d(vx, vy)

    def _step_raw(self, raw_action: np.ndarray) -> tuple[dict[str, Any], float, bool, dict[str, Any]]:
        p = self.physics
        act = np.asarray(raw_action, dtype=np.float32).copy()
        if p.action_remap == "swap":
            act = act[::-1].copy()
        elif p.action_remap == "delay1":
            prev = self._prev_raw_action.copy()
            self._prev_raw_action = act
            act = prev

        scaled_act = np.array([act[0] * p.gain_x, act[1] * p.gain_y], dtype=np.float32)
        target_pos = self.env.agent.position + scaled_act * self.env.action_scale

        self.env.n_contact_points = 0
        self.env.latest_action = scaled_act
        n_substeps = int(1 / (self.env.dt * self.env.control_hz))
        for _ in range(n_substeps):
            acc = self.env.k_p * (target_pos - self.env.agent.position) + self.env.k_v * (
                self._Vec2d(0.0, 0.0) - self.env.agent.velocity
            )
            self.env.agent.velocity += acc * self.env.dt
            self.env.space.step(self.env.dt)
            self._enforce_hidden_wall_and_stick_slip()

        state = self.env._get_obs()
        proprio = np.concatenate((state[:2], state[-2:]))
        obs = {"proprio": proprio, "state": state}
        info = self.env._get_info()
        terminated, dist = self.env.eval_state(self.env.goal_state, state)
        return obs, float(-dist), bool(terminated), info

    def step_block(self, action_block: np.ndarray) -> tuple[dict[str, Any], np.ndarray, bool, dict[str, Any]]:
        """Execute a block of shape (action_block, 2) or (10,) raw actions."""
        arr = np.asarray(action_block, dtype=np.float32).reshape(self.action_block, 2)
        arr = np.clip(arr, -1.0, 1.0)
        any_success = False
        last_obs: dict[str, Any] = {}
        last_info: dict[str, Any] = {}
        total_contacts = 0
        for step_a in arr:
            obs, _, term, info = self._step_raw(step_a)
            any_success = any_success or term
            total_contacts += int(info.get("n_contact_points", 0))
            last_obs, last_info = obs, info
        last_info["block_contacts"] = total_contacts
        return last_obs, self.render(), any_success, last_info

    def get_snapshot(self) -> dict[str, Any]:
        """Snapshot full Pymunk body state for paired counterfactual evaluation ONLY."""
        return {
            "agent_pos": tuple(self.env.agent.position),
            "agent_vel": tuple(self.env.agent.velocity),
            "block_pos": tuple(self.env.block.position),
            "block_angle": float(self.env.block.angle),
            "block_vel": tuple(self.env.block.velocity),
            "block_ang_vel": float(self.env.block.angular_velocity),
            "goal_state": self.env.goal_state.copy(),
            "physics": asdict(self.physics),
            "prev_raw_action": self._prev_raw_action.copy(),
        }

    def restore_snapshot(self, snap: dict[str, Any]) -> None:
        """Restore exact Pymunk body state for paired counterfactual evaluation ONLY."""
        self.physics = PhysicsConfig(**snap["physics"])
        self._apply_physics_to_bodies()
        self.env.agent.position = snap["agent_pos"]
        self.env.agent.velocity = snap["agent_vel"]
        self.env.block.position = snap["block_pos"]
        self.env.block.angle = snap["block_angle"]
        self.env.block.velocity = snap["block_vel"]
        self.env.block.angular_velocity = snap["block_ang_vel"]
        self.env._set_goal_state(snap["goal_state"].copy())
        self._prev_raw_action = snap["prev_raw_action"].copy()
        self.env.space.reindex_shapes_for_body(self.env.agent)
        self.env.space.reindex_shapes_for_body(self.env.block)

    def render(self) -> np.ndarray:
        return self.env.render()

    def close(self) -> None:
        self.env.close()
