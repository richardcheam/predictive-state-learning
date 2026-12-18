"""Fast CPU unit tests for Stage 1 models, LeMemoire recipe, and CEM planner."""

import json
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import torch
import zstandard
from torch import nn

from nig_cwm.stage1 import run_stage1 as rs1
from nig_cwm.stage1.cem_planner import CEMConfig, UnifiedCEMPlanner
from nig_cwm.stage1.lewm_loader import FrozenLeWMWrapper
from nig_cwm.stage1.models import (
    ALPaCAJEPAAdapter,
    CWMAdapter,
    LeMemoireAdapter,
    NIGCWMJEPAAdapter,
    NominalLeWMAdapter,
    OracleJEPAAdapter,
    build_history_features_seq,
)
from nig_cwm.stage1.pusht_shifted import PhysicsConfig, sample_physics
from nig_cwm.whitening import LatentPreWhitener


class _MockLeWM(nn.Module):
    def __init__(self, d: int = 192, hs: int = 3) -> None:
        super().__init__()
        self.predictor = nn.Module()
        self.predictor.num_frames = hs
        self.encoder = nn.Linear(3 * 224 * 224, d)
        self.projector = nn.Identity()
        self.action_encoder = nn.Linear(10, d)
        self.pred_net = nn.Linear(2 * d, d)

    def _encode_pixels(self, pix: torch.Tensor) -> torch.Tensor:
        cls = self.encoder(pix.reshape(pix.shape[0], -1))
        return cls

    def predict(self, emb: torch.Tensor, act_emb: torch.Tensor) -> torch.Tensor:
        return emb + 0.1 * torch.tanh(self.pred_net(torch.cat([emb, act_emb], dim=-1)))


def _make_wrapper() -> FrozenLeWMWrapper:
    lewm = _MockLeWM()
    w = LatentPreWhitener(dim=192).fit(torch.randn(300, 192))
    return FrozenLeWMWrapper(lewm, w, np.zeros(2, dtype=np.float32), np.ones(2, dtype=np.float32))


def test_stage1_parameter_matching() -> None:
    wrap = _make_wrapper()
    mem = LeMemoireAdapter(wrap)
    nig = NIGCWMJEPAAdapter(wrap)
    alp = ALPaCAJEPAAdapter(wrap)
    ora = OracleJEPAAdapter(wrap)

    bb_mem = sum(p.numel() for p in mem.backbone_parameters() if p.requires_grad)
    bb_nig = sum(p.numel() for p in nig.backbone_parameters() if p.requires_grad)
    bb_alp = sum(p.numel() for p in alp.backbone_parameters() if p.requires_grad)
    bb_ora = sum(p.numel() for p in ora.backbone_parameters() if p.requires_grad)
    assert bb_mem > 0 and bb_mem == bb_nig == bb_alp == bb_ora

    c_mem = sum(p.numel() for p in mem.head_parameters() if p.requires_grad)
    c_nig = sum(p.numel() for p in nig.head_parameters() if p.requires_grad)
    c_alp = sum(p.numel() for p in alp.head_parameters() if p.requires_grad)
    c_ora = sum(p.numel() for p in ora.head_parameters() if p.requires_grad)
    assert abs(c_nig - c_mem) / c_mem < 0.05
    assert abs(c_alp - c_mem) / c_mem < 0.05
    assert abs(c_ora - c_mem) / c_mem < 0.05
    assert all(not p.requires_grad for p in wrap.lewm.encoder.parameters())


def test_oracle_zero_init_equals_nominal_p0() -> None:
    torch.manual_seed(0)
    wrap = _make_wrapper()
    ora = OracleJEPAAdapter(wrap)
    raw_seq = torch.randn(2, 6, 192)
    a_sc = torch.randn(2, 5, 10)
    act_seq = wrap.encode_scaled_action_block(a_sc)
    h_seq = build_history_features_seq(raw_seq, a_sc)
    c_true = torch.randn(2, 9)

    for mode_train in (False, True):
        ora.train(mode_train)
        pred_ora = ora.predict_next_raw(raw_seq[:, :3], act_seq[:, :3], h_seq[:, 2], c_true)
        pred_nom = wrap.predict_next_raw(raw_seq[:, :3], act_seq[:, :3])
        assert float((pred_ora - pred_nom).abs().max().item()) < 1e-6

    # One optimization step on Oracle must NOT mutate frozen wrapper predictor weights
    w_before = wrap.lewm.pred_net.weight.detach().clone()
    opt = torch.optim.AdamW(ora.parameters(), lr=1e-2)
    opt.zero_grad()
    loss, l1, l5 = ora.combined_loss(raw_seq, act_seq, a_sc, h_seq, c_true, t_start=0, rollout_steps=5)
    assert torch.isfinite(loss) and torch.isfinite(l1) and torch.isfinite(l5)
    loss.backward()
    opt.step()
    assert torch.equal(w_before, wrap.lewm.pred_net.weight.detach())

    z_diag = wrap.standardize_diag(raw_seq)
    assert z_diag.shape == raw_seq.shape and torch.isfinite(z_diag).all()


def test_lememoire_zero_init_and_empty_memory() -> None:
    torch.manual_seed(0)
    wrap = _make_wrapper()
    mem = LeMemoireAdapter(wrap)
    e_empty = mem.read_memory(None, None)
    assert e_empty.shape == (1, 192)
    assert float(e_empty.abs().max().item()) == 0.0

    opt = torch.optim.AdamW(mem.parameters(), lr=1e-2)
    raw_seq = torch.randn(2, 8, 192)
    act_seq = torch.randn(2, 7, 192)
    rows = torch.randn(2, 4, 768)
    mask = torch.tensor([[True, True, False, False], [False, False, False, False]])
    for _ in range(2):
        opt.zero_grad()
        loss = mem.rollout_loss(raw_seq, act_seq, rows, mask, t_start=2, rollout_steps=5)
        loss.backward()
        opt.step()
    assert torch.isfinite(loss)
    assert mem.e_empty.grad is not None and float(mem.e_empty.grad.abs().sum()) > 0.0


def test_stage1_adapters_and_cem_planner_smoke() -> None:
    torch.manual_seed(1)
    wrap = _make_wrapper()
    planner = UnifiedCEMPlanner(wrap, CEMConfig(horizon=3, num_samples=16, topk=4, n_steps=2))

    raw_hist = torch.randn(1, 3, 192)
    act_hist = torch.randn(1, 2, 192)
    a_sc_hist = torch.randn(1, 2, 10)
    raw_goal = torch.randn(1, 192)

    # Nominal & CWM
    nom = NominalLeWMAdapter(wrap)
    cwm = CWMAdapter(wrap)
    a_nom = planner.plan_next_block("nominal", nom, None, raw_hist, act_hist, a_sc_hist, raw_goal, rng_seed=0)
    a_cwm = planner.plan_next_block("cwm", cwm, torch.zeros(1, 192), raw_hist, act_hist, a_sc_hist, raw_goal, rng_seed=0)
    assert a_nom.shape == (5, 2) and a_cwm.shape == (5, 2)

    # NIG-CWM (standard + 2F in-range & OOD fallback + rollout joint loss)
    nig = NIGCWMJEPAAdapter(wrap, r=8, beta=0.95)
    raw_seq = torch.randn(2, 7, 192)
    a_sc = torch.randn(2, 6, 10)
    act_seq = wrap.encode_scaled_action_block(a_sc)
    h_seq = build_history_features_seq(raw_seq, a_sc)
    nig.zero_grad()
    loss_n, st_n, _ = nig.forward_sequence_with_rollout(raw_seq, act_seq, a_sc, h_seq, t_start=1, rollout_steps=5)
    loss_n.backward()
    assert torch.isfinite(loss_n)
    assert any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0 for p in nig.backbone_parameters())
    assert any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0 for p in nig.head_parameters())

    st1 = nig.init_state(1, torch.device("cpu"), torch.float32)
    a_n1 = planner.plan_next_block("nig_cwm", nig, st1, raw_hist, act_hist, a_sc_hist, raw_goal, rng_seed=0)
    a_n2 = planner.plan_next_block("nig_cwm_2f", nig, st1, raw_hist, act_hist, a_sc_hist, raw_goal, rng_seed=0, tau_ood=100.0)
    a_n2_ood = planner.plan_next_block("nig_cwm_2f", nig, st1, raw_hist, act_hist, a_sc_hist, raw_goal, rng_seed=0, tau_ood=1e-6)
    assert a_n1.shape == (5, 2) and a_n2.shape == (5, 2) and a_n2_ood.shape == (5, 2)

    # ALPaCA
    alp = ALPaCAJEPAAdapter(wrap, r=8, beta=0.95)
    alp.zero_grad()
    loss_a, st_a = alp.forward_sequence_with_rollout(raw_seq, act_seq, a_sc, h_seq, t_start=1, rollout_steps=5)
    loss_a.backward()
    assert torch.isfinite(loss_a)
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in alp.backbone_parameters())
    a_alp = planner.plan_next_block("alpaca", alp, alp.init_state(1, torch.device("cpu"), torch.float32), raw_hist, act_hist, a_sc_hist, raw_goal, rng_seed=0)
    assert a_alp.shape == (5, 2)

    # plan_sequence warm-start & PhysicsConfig nominal friction == 0.0
    seq_blocks, seq_mean = planner.plan_sequence("nominal", nom, None, raw_hist, act_hist, a_sc_hist, raw_goal, rng_seed=0)
    assert seq_blocks.shape == (planner.cfg.horizon, 5, 2)
    assert seq_mean.shape == (planner.cfg.horizon, 10)
    assert "init_cost" in planner.last_plan_stats and "final_cost" in planner.last_plan_stats
    seq_blocks2, _ = planner.plan_sequence(
        "nominal", nom, None, raw_hist, act_hist, a_sc_hist, raw_goal, rng_seed=1, init_mean=seq_mean[1:]
    )
    assert seq_blocks2.shape == (planner.cfg.horizon, 5, 2)
    assert PhysicsConfig().block_friction == 0.0


def test_relative_whitener_and_inverse_action_scale() -> None:
    torch.manual_seed(0)
    low_rank = torch.randn(64, 4) @ torch.randn(4, 16)
    w = LatentPreWhitener(dim=16, eps_w=1e-5, relative_eps=0.05).fit(low_rank)
    assert w.eigenvalue_stats["eff_eps"] >= 0.05 * w.eigenvalue_stats["mean"] - 1e-12
    assert w.eigenvalue_stats["min"] < w.eigenvalue_stats["eff_eps"]
    # Inverse action scale round-trip
    wrap = FrozenLeWMWrapper(
        _MockLeWM(),
        LatentPreWhitener(dim=192).fit(torch.randn(200, 192)),
        np.array([0.1, -0.2], dtype=np.float32),
        np.array([0.2, 0.25], dtype=np.float32),
    )
    raw = torch.randn(3, 5, 2)
    rt = wrap.inverse_scale_action_block(wrap.scale_action_block(raw))
    assert torch.allclose(rt, raw.reshape(3, 10), atol=1e-6)


def test_physics_sampling_regimes() -> None:
    rng = np.random.default_rng(42)
    saw_joint_stick_wall = False
    max_gain_seen = 0.0
    for _ in range(40):
        p_tr, _ = sample_physics(rng, "train")
        assert p_tr.action_remap == "none"
        max_gain_seen = max(max_gain_seen, p_tr.gain_x, p_tr.gain_y)
        if p_tr.stick_threshold > 0.0 and p_tr.wall_axis != "none":
            saw_joint_stick_wall = True
    assert saw_joint_stick_wall
    assert max_gain_seen > 1.55

    for reg in ("nominal", "train", "regime1_mult", "regime2_switch", "regime3_ood", "regime4_midswitch"):
        p1, p2 = sample_physics(rng, reg)
        assert isinstance(p1, PhysicsConfig)
        assert p1.to_oracle_vector().shape == (9,)
        if reg == "regime4_midswitch":
            assert p2 is not None
        if reg == "regime3_ood":
            assert p1.action_remap in ("swap", "delay1")
        else:
            assert p1.action_remap == "none"


def test_stage1_end_to_end_mock_pipeline(tmp_path: Path, monkeypatch) -> None:
    """Execute full run_stage1 pipeline end-to-end on tiny mock H5 + mock PushT env."""
    # Create tiny compressed pusht_expert_train.h5.zst (4 episodes x 45 raw steps)
    h5_path = tmp_path / "pusht_expert_train.h5"
    zst_path = tmp_path / "pusht_expert_train.h5.zst"
    n_eps, ep_l = 4, 45
    with h5py.File(h5_path, "w") as f:
        f.create_dataset("ep_len", data=np.full(n_eps, ep_l, dtype=np.int64))
        f.create_dataset("ep_offset", data=np.arange(n_eps, dtype=np.int64) * ep_l)
        f.create_dataset("action", data=np.random.default_rng(0).normal(0, 0.2, size=(n_eps * ep_l, 2)).astype(np.float32))
        f.create_dataset("state", data=np.random.default_rng(2).uniform(100, 350, size=(n_eps * ep_l, 5)).astype(np.float32))
        f.create_dataset("pixels", data=np.random.default_rng(1).integers(0, 255, size=(n_eps * ep_l, 64, 64, 3), dtype=np.uint8))
    with h5_path.open("rb") as src, zst_path.open("wb") as dst:
        zstandard.ZstdCompressor().copy_stream(src, dst)
    h5_path.unlink()

    weights_path = tmp_path / "weights.pt"
    config_path = tmp_path / "config.json"
    weights_path.write_bytes(b"mock")
    config_path.write_text(json.dumps({"mock": True}))

    class _MockEncoder(nn.Module):
        def __init__(self, d: int = 192) -> None:
            super().__init__()
            self.proj = nn.Linear(3 * 224 * 224, d)

        def forward(self, x: torch.Tensor, interpolate_pos_encoding: bool = True):
            tok = self.proj(x.reshape(x.shape[0], -1)).unsqueeze(1)
            return SimpleNamespace(last_hidden_state=tok)

    mock_lewm = _MockLeWM()
    mock_lewm.encoder = _MockEncoder()

    class _MockPushTInner:
        def __init__(self) -> None:
            self.state = np.zeros(7, dtype=np.float64)
            self.goal_state = np.array([100.0, 100.0, 160.0, 100.0, 0.0, 0.0, 0.0], dtype=np.float64)

        def _get_obs(self) -> np.ndarray:
            return self.state.copy()

        def eval_state(self, goal_state: np.ndarray, cur_state: np.ndarray) -> tuple[bool, float]:
            dist = float(np.linalg.norm(goal_state[:4] - cur_state[:4]))
            return dist < 20.0, dist

    class _MockShiftedEnv:
        def __init__(self, resolution: int = 224, action_block: int = 5, with_target: bool = True) -> None:
            self.action_block = action_block
            self.with_target = with_target
            self.physics = PhysicsConfig()
            self.env = _MockPushTInner()

        def reset(self, *, seed: int, physics: PhysicsConfig | None = None, state=None, goal_state=None):
            self.physics = physics or PhysicsConfig()
            rng = np.random.default_rng(seed)
            self.env.state = (
                state.copy()
                if state is not None
                else np.array([120.0, 120.0, 150.0, 150.0, 0.0, 0.0, 0.0], dtype=np.float64) + rng.normal(0, 5, 7)
            )
            self.env.goal_state = (
                goal_state.copy() if goal_state is not None else np.array([120.0, 120.0, 200.0, 150.0, 0.0, 0.0, 0.0])
            )
            rgb = self._render()
            obs = {"state": self.env.state.copy(), "proprio": np.concatenate([self.env.state[:2], self.env.state[-2:]])}
            return {"obs": obs, "info": {}, "goal_rgb": rgb.copy()}, rgb

        def set_physics(self, physics: PhysicsConfig) -> None:
            self.physics = physics

        def _render(self) -> np.ndarray:
            img = np.zeros((64, 64, 3), dtype=np.uint8)
            bx = int(np.clip(self.env.state[2] / 8.0, 2, 61))
            by = int(np.clip(self.env.state[3] / 8.0, 2, 61))
            img[by - 2 : by + 2, bx - 2 : bx + 2] = 255
            return img

        def step_block(self, action_block: np.ndarray):
            arr = np.asarray(action_block, dtype=np.float32).reshape(self.action_block, 2)
            mean_a = arr.mean(axis=0)
            self.env.state[0:2] += 15.0 * mean_a * np.array([self.physics.gain_x, self.physics.gain_y])
            # Move block strongly so oracle vs nominal differ & reachable goal passes 35px check
            self.env.state[2:4] += 25.0 * mean_a * np.array([self.physics.gain_x, self.physics.gain_y])
            term, _ = self.env.eval_state(self.env.goal_state, self.env.state)
            obs = {"state": self.env.state.copy(), "proprio": np.concatenate([self.env.state[:2], self.env.state[-2:]])}
            return obs, self._render(), term, {"block_contacts": int(np.linalg.norm(mean_a) > 0.3)}

        def get_snapshot(self):
            return {"state": self.env.state.copy(), "goal": self.env.goal_state.copy(), "physics": self.physics}

        def restore_snapshot(self, snap):
            self.env.state = snap["state"].copy()
            self.env.goal_state = snap["goal"].copy()
            self.physics = snap["physics"]

        def close(self) -> None:
            pass

    monkeypatch.setattr(rs1, "verify_sha256", lambda p, expected: expected)
    monkeypatch.setattr(rs1, "load_frozen_lewm", lambda *args, **kwargs: mock_lewm.eval())
    monkeypatch.setattr(rs1, "ShiftedPushTEnv", _MockShiftedEnv)
    monkeypatch.setattr(rs1, "CEMConfig", lambda: CEMConfig(horizon=2, num_samples=8, topk=3, n_steps=2))

    small_cfg = rs1.Stage1Config(
        n_whitener_eps=2,
        n_nominal_val_eps=2,
        n_nominal_cl_eps=2,
        n_train_eps=8,
        n_val_inrange_eps=4,
        n_eval_eps=4,
        train_blocks=7,
        eval_blocks=6,
        cf_context_blocks=3,
        epochs=2,
        batch_size=4,
        seeds=(0,),
        enable_preflight_fail_fast=False,
    )
    out_dir = tmp_path / "out"
    res = rs1.run_stage1(weights_path, config_path, zst_path, out_dir, cfg=small_cfg)
    assert res["verdict"] in ("GATE0_CONFIRMED_NO_HEADROOM", "KILL", "PASS")
    assert (out_dir / "preflight_diagnostics.json").is_file()
    assert (out_dir / "stage1_results.json").is_file()
    assert (out_dir / "gate0_summary.json").is_file()

    # Verify fail-fast triggers cleanly on broken mock dynamics
    ff_cfg = rs1.Stage1Config(
        n_whitener_eps=2,
        n_nominal_val_eps=2,
        n_nominal_cl_eps=2,
        n_train_eps=8,
        n_val_inrange_eps=4,
        n_eval_eps=4,
        train_blocks=7,
        eval_blocks=6,
        cf_context_blocks=3,
        epochs=2,
        batch_size=4,
        seeds=(0,),
        enable_preflight_fail_fast=True,
    )
    ff_out = tmp_path / "out_ff"
    res_ff = rs1.run_stage1(weights_path, config_path, zst_path, ff_out, cfg=ff_cfg)
    assert res_ff["verdict"] == "PREFLIGHT_FAIL"
    assert (ff_out / "preflight_diagnostics.json").is_file()

