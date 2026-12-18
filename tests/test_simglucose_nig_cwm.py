"""Fast CPU unit tests for Step A NIG-CWM on simglucose (FDA UVA/Padova T1D)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from nig_cwm.simglucose.env import (
    NOMINAL_ADULT_PATIENTS,
    TEST_PATIENTS,
    TRAIN_PATIENTS,
    ShiftedSimglucoseEnv,
    T1DPhysicsConfig,
    compute_glycemic_metrics,
    sample_t1d_regime,
)
from nig_cwm.simglucose.models import (
    ALPaCAT1DAdapter,
    LeMemoireT1DAdapter,
    NIGCWMT1DAdapter,
    OracleT1DAdapter,
    build_t1d_history_seq,
)
from nig_cwm.simglucose.mpc import GlycemicMPCConfig, GlycemicMPCPlanner
from nig_cwm.simglucose.run_step_a import StepAConfig, _eval_f2_episodes_t1d, run_step_a
from nig_cwm.simglucose.sigreg_jepa import fit_frozen_sigreg_jepa, normalize_action_pair


def test_t1d_patient_split_disjointness_and_regimes() -> None:
    assert len(TRAIN_PATIENTS) == 18
    assert len(TEST_PATIENTS) == 12
    assert set(TRAIN_PATIENTS).isdisjoint(set(TEST_PATIENTS))
    assert set(NOMINAL_ADULT_PATIENTS).issubset(set(TRAIN_PATIENTS))

    rng = np.random.default_rng(7)
    saw_joint_switch = False
    for _ in range(50):
        p_tr, _ = sample_t1d_regime(rng, "train")
        assert p_tr.patient_name in TRAIN_PATIENTS
        assert p_tr.ood_shock == "none"
        if p_tr.ke2_override is not None and p_tr.u_sat_threshold < 1.0:
            saw_joint_switch = True
    assert saw_joint_switch

    for reg in ("pretrain_adult_nominal", "regime1_mult", "regime2_switch", "regime3_ood", "regime4_midswitch"):
        p1, p2 = sample_t1d_regime(rng, reg)
        expected_pool = NOMINAL_ADULT_PATIENTS if reg == "pretrain_adult_nominal" else TEST_PATIENTS
        assert p1.patient_name in expected_pool
        assert p1.to_oracle_vector().shape == (10,)
        if reg == "regime4_midswitch":
            assert p2 is not None and p2.patient_name == p1.patient_name


def test_t1d_snapshot_restore_and_saturation() -> None:
    env = ShiftedSimglucoseEnv(dt_min=20)
    phys_sat = T1DPhysicsConfig(patient_name="adult#001", u_sat_threshold=0.12)
    env.reset(seed=0, physics=phys_sat, random_init_bg=False)
    for _ in range(5):
        env.step(0.022, announced_meal_g=0.0)
    snap = env.get_snapshot()

    o1, i1 = env.step(0.45, announced_meal_g=60.0)
    assert env.overflow_depot_u > 0.0
    env.restore_snapshot(snap)
    o2, i2 = env.step(0.45, announced_meal_g=60.0)
    assert np.allclose(o1, o2, atol=1e-6)
    assert abs(i1["bg_true"] - i2["bg_true"]) < 1e-6

    m = compute_glycemic_metrics(np.array([65.0, 100.0, 140.0, 200.0]))
    assert abs(m["tir_pct"] - 50.0) < 1e-6 and abs(m["hypo_pct"] - 25.0) < 1e-6


def _make_tiny_wrapper():
    rng = np.random.default_rng(0)
    obs = np.zeros((10, 20, 3), dtype=np.float32)
    obs[..., 0] = 130.0 + rng.normal(0.0, 25.0, size=(10, 20))
    obs[..., 1] = 0.02 + rng.uniform(0.0, 0.2, size=(10, 20))
    act = rng.uniform(0.0, 0.3, size=(10, 19, 2)).astype(np.float32)
    wrapper, stats = fit_frozen_sigreg_jepa(
        obs,
        act,
        obs[:4],
        nominal_adult_obs=obs[:4],
        nominal_adult_act=act[:4],
        val_act=act[:4],
        epochs=3,
        batches_per_epoch=4,
        rollout_steps=4,
        batch_size=5,
        seed=0,
    )
    return wrapper, stats


def test_sigreg_matching_oracle_zero_init_and_nonzero_jac() -> None:
    torch.manual_seed(0)
    wrap, stats = _make_tiny_wrapper()
    assert "probe_val_r2" in stats and "p0_meal_60g_delta_bg_h6" in stats and all(not p.requires_grad for p in wrap.parameters())

    mem = LeMemoireT1DAdapter(wrap)
    nig = NIGCWMT1DAdapter(wrap)
    alp = ALPaCAT1DAdapter(wrap)
    ora = OracleT1DAdapter(wrap)

    bb_cnts = [sum(p.numel() for p in m.backbone_parameters() if p.requires_grad) for m in (mem, nig, alp, ora)]
    assert bb_cnts[0] > 0 and len(set(bb_cnts)) == 1

    c_mem = sum(p.numel() for p in mem.head_parameters() if p.requires_grad)
    for name, mod in (("nig", nig), ("alp", alp), ("ora", ora)):
        c_mod = sum(p.numel() for p in mod.head_parameters() if p.requires_grad)
        assert abs(c_mod - c_mem) / c_mem < 0.05, f"{name} head count {c_mod} vs mem {c_mem}"

    z_seq = torch.randn(3, 10, 32)
    act_raw = torch.rand(3, 9, 2) * 0.3
    a_emb = wrap.encode_action(act_raw.reshape(-1, 2)).reshape(3, 9, 32)
    a_norm = normalize_action_pair(act_raw)
    h_seq = build_t1d_history_seq(z_seq, a_norm)
    c_true = torch.randn(3, 10)

    # Zero-init equality Oracle === P_0 and non-mutation of frozen wrapper.predictor
    for tr_mode in (False, True):
        ora.train(tr_mode)
        po = ora.predict_next_raw(z_seq[:, :3], a_emb[:, :3], h_seq[:, 2], c_true)
        pn = wrap.predict_next_raw(z_seq[:, :3], a_emb[:, :3])
        assert float((po - pn).abs().max().item()) < 1e-6

    w0 = wrap.predictor.net[0].weight.detach().clone()
    opt_o = torch.optim.AdamW(ora.parameters(), lr=1e-2)
    loss_o, _, _ = ora.combined_loss(z_seq, a_emb, a_norm, h_seq, c_true, t_start=2, rollout_steps=5)
    loss_o.backward()
    opt_o.step()
    assert torch.equal(w0, wrap.predictor.net[0].weight.detach())

    # NIG-CWM Delta(h, 0) === 0 AND non-zero Jacobian at u=0 + finite rollout grads
    u0 = torch.zeros(3, 8)
    assert float(nig.head.delta(h_seq[:, 2], u0).abs().max().item()) == 0.0
    j0 = nig.compute_jacobian(h_seq[:, 2], u0)
    assert float(j0.norm().item()) > 1e-4

    nig.zero_grad()
    ln, _, _ = nig.forward_sequence_with_rollout(z_seq, a_emb, a_norm, h_seq, t_start=2, rollout_steps=5)
    ln.backward()
    assert torch.isfinite(ln)
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in nig.backbone_parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in nig.head_parameters())

    alp.zero_grad()
    la, _ = alp.forward_sequence_with_rollout(z_seq, a_emb, a_norm, h_seq, t_start=2, rollout_steps=5)
    la.backward()
    assert torch.isfinite(la)

    # LeMemoire empty memory == 0 and gradient flows into e_empty after step 1 updates zero-init output
    assert float(mem.read_memory(None, None).abs().max().item()) == 0.0
    opt_m = torch.optim.AdamW(mem.parameters(), lr=1e-2)
    for _ in range(2):
        opt_m.zero_grad()
        lm = mem.rollout_loss(z_seq, a_emb, torch.zeros(3, 0, 128), torch.zeros(3, 0, dtype=torch.bool), t_start=2, rollout_steps=5)
        lm.backward()
        opt_m.step()
    assert mem.e_empty.grad is not None and float(mem.e_empty.grad.abs().sum().item()) > 0.0

    # Peak F2 helper smoke test
    f2_peaks = _eval_f2_episodes_t1d(nig, {"z": z_seq, "h_feat": h_seq, "a_emb": a_emb})
    assert len(f2_peaks) == 3 and all(np.isfinite(v) and v > 0.0 for v in f2_peaks)

    # Glycemic MPC planner smoke test (nominal + nig_cwm_2f in-range, IOB non-meal cap & OOD fallback)
    planner = GlycemicMPCPlanner(wrap, GlycemicMPCConfig(horizon=4, num_samples=16, topk=4, n_iters=2))
    st1 = nig.init_state(1, torch.device("cpu"), torch.float32)
    u_nom = planner.plan_next_insulin("nominal", wrap, None, z_seq[:1, :3], a_emb[:1, :2], a_norm[:1, :2], 145.0, 55.0, rng_seed=0, iob_u=0.8)
    u_iob_cap = planner.plan_next_insulin("nominal", wrap, None, z_seq[:1, :3], a_emb[:1, :2], a_norm[:1, :2], 165.0, 0.0, rng_seed=0, iob_u=2.5)
    u_2f = planner.plan_next_insulin("nig_cwm_2f", nig, st1, z_seq[:1, :3], a_emb[:1, :2], a_norm[:1, :2], 145.0, 55.0, rng_seed=0, iob_u=0.8, tau_ood=100.0)
    u_ood = planner.plan_next_insulin("nig_cwm_2f", nig, st1, z_seq[:1, :3], a_emb[:1, :2], a_norm[:1, :2], 145.0, 55.0, rng_seed=0, iob_u=0.8, tau_ood=1e-6)
    assert 0.0 <= u_nom <= 0.65 and 0.0 <= u_iob_cap <= 0.035 + 1e-6 and 0.0 <= u_2f <= 0.65 and u_ood <= 0.021


def test_step_a_tiny_end_to_end_smoke(tmp_path: Path) -> None:
    small_cfg = StepAConfig(
        n_steps=34,
        chunk_len=14,
        window_len=8,
        cf_horizon=4,
        n_pretrain_eps=6,
        n_pretrain_adult_eps=3,
        n_probe_val_eps=4,
        n_nominal_cl_eps=2,
        n_train_eps=8,
        n_val_inrange_eps=3,
        n_eval_eps=3,
        n_g3_per_regime=2,
        n_r0_eps=2,
        epochs_jepa=3,
        epochs_adapt=2,
        batch_size=4,
        seeds=(0, 1),
        enable_preflight_fail_fast=False,
    )
    out_dir = tmp_path / "out"
    cache_dir = tmp_path / "cache"
    res = run_step_a(out_dir, cache_dir, cfg=small_cfg)
    assert res["verdict"] in ("GATE0_NO_HEADROOM_SIMGLUCOSE", "KILL", "PASS")
    assert res["peak_rss_gb"] < 5.5
    assert (out_dir / "preflight.json").is_file()
    assert (out_dir / "gate0_summary.json").is_file()
    assert (out_dir / "stage_a_results.json").is_file()
