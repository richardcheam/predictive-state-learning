"""Fast local CPU unit & mock end-to-end tests for Step B (counterfactual-WM adapters & gates)."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from nig_cwm.cwm_bench.envs import DisturbanceEvent, apply_command_disturbance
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
from nig_cwm.cwm_bench.run_step_b import StepBConfig, run_step_b


def test_cwm_bench_param_matching_and_identities() -> None:
    torch.manual_seed(0)
    for adim in (2, 20):
        f_nom = BlindFactualPredictor(z_dim=384, a_dim=adim, hidden_dim=128)
        nig = NIGCWMCWMAdapter(f_nom, r=8)
        alp = ALPaCACWMAdapter(f_nom, r=8)
        mem = LeMemoireCWMAdapter(f_nom)
        ora = OracleCWMAdapter(f_nom, c_dim=3)

        cnt = lambda m: sum(p.numel() for p in m.parameters() if p.requires_grad)
        cm = cnt(mem)
        for name, mod in (("nig", nig), ("alp", alp), ("ora", ora)):
            ratio = abs(cnt(mod) - cm) / cm
            assert ratio < 0.03, f"a_dim={adim} {name} count {cnt(mod)} vs mem {cm} ({ratio:.3f})"

        z = torch.randn(4, 384)
        a = torch.randn(4, adim) * 0.2
        c = torch.randn(4, 3)
        with torch.no_grad():
            z_base = f_nom(z, a)
            assert float((ora.predict_next(z, a, c, z_base_next=z_base) - z_base).abs().max().item()) == 0.0
            assert float(nig.head.delta(f_nom.normalize_inputs(z, a), torch.zeros(4, 8)).abs().max().item()) == 0.0

        j0 = nig.compute_jacobian(f_nom.normalize_inputs(z, a), torch.zeros(4, 8))
        assert float(j0.norm().item()) > 1e-4

        # Gradient flow check for NIG-CWM, ALPaCA, LeMemoire
        z_seq = torch.randn(3, 6, 384)
        a_seq = torch.randn(3, 5, adim) * 0.2
        loss_n, _, info_n = nig.forward_sequence(z_seq, a_seq)
        loss_n.backward()
        assert torch.isfinite(loss_n) and info_n["sigma_hat_sq"].shape == (3, 5)
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in nig.parameters())

        loss_a, _ = alp.forward_sequence(z_seq, a_seq)
        loss_a.backward()
        assert torch.isfinite(loss_a)

        zb = f_nom(z_seq[:, :-1], a_seq).detach()
        rows = mem.build_rows(z_seq[:, :-1], a_seq, z_seq[:, 1:], zb)
        mask = torch.ones(3, 5, dtype=torch.bool)
        mask[0] = False  # includes empty-memory row
        opt_m = torch.optim.AdamW(mem.parameters(), lr=1e-2)
        for _ in range(2):
            opt_m.zero_grad()
            lm = mem.batch_loss(z_seq[:, 2], a_seq[:, 2], z_seq[:, 3], zb[:, 2], rows, mask)
            lm.backward()
            opt_m.step()
        assert mem.e_empty.grad is not None and float(mem.e_empty.grad.abs().sum().item()) > 0.0
        assert mem.row_mlp[0].weight.grad is not None and float(mem.row_mlp[0].weight.grad.abs().sum().item()) > 0.0


def test_cwm_transport_and_disturbance_laws() -> None:
    torch.manual_seed(1)
    f_nom = BlindFactualPredictor(z_dim=16, a_dim=2, hidden_dim=32)
    ro = PhysicalReadoutHead(z_dim=16, p_dim=2, hidden_dim=32)
    cwm = CWMTransportAdapter(f_nom, ro)
    z_t = torch.randn(5, 16)
    a_f = torch.randn(5, 2) * 0.2
    z_obs = torch.randn(5, 16)
    a_q = torch.randn(5, 4, 2) * 0.2
    a_q[:, 0] = a_f  # index 0 is executed action

    z_cf = cwm.predict_cf_latent(z_t, a_f, z_obs, a_q)
    pi_cf = cwm.predict_cf_readout(z_t, a_f, z_obs, a_q)
    assert torch.allclose(z_cf[:, 0], z_obs, atol=1e-6)
    assert torch.allclose(pi_cf[:, 0], ro(z_obs), atol=1e-5)

    # Zero-u_hat / zero-init anchored Oracle and anchored NIG-CWM must equal Additive CWM identically
    ora = OracleCWMAdapter(f_nom, c_dim=3, hidden_dim=32)
    nig = NIGCWMCWMAdapter(f_nom, r=4, hidden_dim=32)
    with torch.no_grad():
        za = z_t.unsqueeze(1).expand(5, 4, 16).reshape(20, 16)
        aq = a_q.reshape(20, 2)
        c_rep = torch.randn(20, 3)
        raw_ora = ora.predict_next(za, aq, c_rep).reshape(5, 4, 16)
        st0 = nig.init_state(20, z_t.device, z_t.dtype)
        raw_nig, _, _ = nig.counterfactual_certificate(st0, za, aq, compute_f1=False)
        raw_nig = raw_nig.reshape(5, 4, 16)
        raw_nom = f_nom(za, aq).reshape(5, 4, 16)
        assert float((apply_residual_transport(z_obs, raw_ora) - apply_residual_transport(z_obs, raw_nom)).abs().max().item()) == 0.0
        assert float((apply_readout_transport(ro, z_obs, raw_ora) - apply_readout_transport(ro, z_obs, raw_nom)).abs().max().item()) == 0.0
        assert float((apply_residual_transport(z_obs, raw_nig) - apply_residual_transport(z_obs, raw_nom)).abs().max().item()) == 0.0
        assert float((apply_readout_transport(ro, z_obs, raw_nig) - apply_readout_transport(ro, z_obs, raw_nom)).abs().max().item()) == 0.0
        assert float((apply_residual_transport(z_obs, raw_ora) - z_cf).abs().max().item()) < 1e-5
        assert float((apply_readout_transport(ro, z_obs, raw_ora) - pi_cf).abs().max().item()) < 1e-5
        assert float((apply_residual_transport(z_obs, raw_nig) - z_cf).abs().max().item()) < 1e-5
        assert float((apply_readout_transport(ro, z_obs, raw_nig) - pi_cf).abs().max().item()) < 1e-5

    direction = np.array([1.0, -1.0])
    a_s = np.array([0.3, -0.2])
    u_sat = apply_command_disturbance(a_s, direction, 0.3827, 0.6095, DisturbanceEvent(eps=0.95, lam=1.0, saturate=True, kind="affine", driver=2.2))
    assert np.all(np.abs(u_sat) <= 1.0)
    u_swap = apply_command_disturbance(a_s, direction, 0.3827, 0.6095, DisturbanceEvent(kind="axis_swap"))
    assert np.allclose(u_swap, np.array([0.2, 0.3]))


@dataclass
class _MockEnv:
    action_limit: float = 0.4


def _mock_pop(n_p: int, n_e: int, n_k: int, d: int, a_dim: int, mode: str, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    ctx_steps = (1, 3, 5)
    max_k = 5
    cz = torch.randn(n_p, n_e, max_k + 1, d) * 0.5
    ca = torch.tensor(rng.uniform(-0.4, 0.4, (n_p, n_e, max_k, a_dim)), dtype=torch.float32)
    qa = torch.tensor(rng.uniform(-0.4, 0.4, (n_p, n_e, len(ctx_steps), n_k, a_dim)), dtype=torch.float32)
    # Construct structured latent/physical target where readout recovers x[:, :2]
    phys = cz[..., :2].clone()
    qp = np.zeros((n_p, n_e, len(ctx_steps), n_k, 2), dtype=np.float32)
    qz = torch.zeros(n_p, n_e, len(ctx_steps), n_k, d)
    for ci, kv in enumerate(ctx_steps):
        qa[:, :, ci, 0] = ca[:, :, kv - 1]
        for q in range(n_k):
            eps_val = 0.6 if mode == "r2a_lam1" else 0.0
            delta = qa[:, :, ci, q, :2] * (1.0 + eps_val)
            qz[:, :, ci, q, :2] = cz[:, :, kv - 1, :2] + delta
            qp[:, :, ci, q] = qz[:, :, ci, q, :2].numpy()
    w = rng.multinomial(n_p, np.full(n_p, 1.0 / n_p), size=16).astype(np.float64)
    return {
        "regime": mode,
        "ctx_steps": list(ctx_steps),
        "ctx_z": cz,
        "ctx_actions": ca,
        "ctx_phys": phys,
        "query_z": qz,
        "query_actions": qa,
        "query_phys": torch.from_numpy(qp),
        "c_true": torch.zeros(n_p, n_e, 3),
        "weights": w,
    }


def test_step_b_mock_pipeline_end_to_end(tmp_path: Path) -> None:
    d, a_dim = 16, 2
    rng = np.random.default_rng(42)
    n_tr = 24
    z_tr = torch.randn(n_tr, 7, d) * 0.5
    act_tr = torch.tensor(rng.uniform(-0.4, 0.4, (n_tr, 6, a_dim)), dtype=torch.float32)
    z_tr[:, 1:, :2] = z_tr[:, :-1, :2] + act_tr
    tr_d = {
        "z": z_tr,
        "actions": act_tr,
        "physical": z_tr[..., :2].clone(),
        "c_true": torch.randn(n_tr, 3),
    }
    pops = {
        reg: _mock_pop(6, 3, 4, d, a_dim, reg, idx)
        for idx, reg in enumerate(("r0_none", "r1_lam0", "r1_lam05", "r2a_lam1", "r2b_sat", "r4_midflip"))
    }
    mock_ret = {
        cond: {
            arm: {
                "attempt_success_pct": [50.0, 60.0, 70.0],
                "attempt3_success_pct": 70.0,
                "attempt3_per_ep_success": [1.0, 0.0, 1.0, 1.0],
                "attempt_mean_dist": [0.2, 0.18, 0.15],
            }
            for arm in ("blind", "cwm", "alpaca", "lememoire", "nig_cwm", "nig_cwm_2f", "oracle")
        }
        for cond in ("none", "r2_persistent", "r4_fresh")
    }
    mock_bundle = {
        "envs": {"hand": _MockEnv()},
        "train_data": {"hand": tr_d},
        "val_inrange": {"hand": {"z": z_tr[:6], "actions": act_tr[:6]}},
        "pops": {"hand": pops},
        "r3_ep": {"hand": {"z": z_tr[:6], "actions": act_tr[:6]}},
        "pop_f1": {
            "hand": {
                "ctx_z": z_tr[:8, :4],
                "ctx_actions": act_tr[:8, :3],
                "qry_actions": act_tr[:8, 3],
                "sim_sens": np.array([1.0, 0.1, 1.1, 0.2, 1.2, 0.1, 0.9, 0.1], dtype=np.float32),
                "unprobed_prefix": np.array([True, False] * 4),
                "large_query": np.array([True, False] * 4),
            }
        },
        "sigma": {"hand": np.array([0.5, 0.5], dtype=np.float32)},
        "retry": {"hand": mock_ret},
    }
    cfg = StepBConfig(
        tasks=("hand",),
        seeds=(0,),
        f_nom_steps=30,
        readout_steps=30,
        epochs_adapt=2,
        batch_size=8,
        run_sim_pytest=False,
        enable_preflight_fail_fast=False,
    )
    res = run_step_b(tmp_path / "out", cfg=cfg, device=torch.device("cpu"), mock_bundle=mock_bundle)
    assert res["verdict"] in ("PREFLIGHT_FAIL", "GATE0_NO_HEADROOM_CWM_BENCH", "KILL", "PASS")
    assert (tmp_path / "out" / "step_b_results.json").is_file()

    # Verify ctx_z_src / ctx_z_dst layout & PREFLIGHT_FAIL plot safety (no gate0 key)
    pop_split = dict(pops["r2a_lam1"])
    cz = pop_split.pop("ctx_z")
    pop_split["ctx_z_src"] = cz[:, :, :-1].clone()
    pop_split["ctx_z_dst"] = cz[:, :, 1:].clone()
    pop_split["query_z"] = pop_split["query_z"][:, :, -1:].expand_as(pop_split["query_z"]).clone()
    pop_split["query_actions"] = pop_split["query_actions"][:, :, -1:].expand_as(pop_split["query_actions"]).clone()
    pop_split["query_phys"] = pop_split["query_phys"][:, :, -1:].expand_as(pop_split["query_phys"]).clone()
    mock_bundle_split = copy.deepcopy(mock_bundle)
    mock_bundle_split["pops"]["hand"]["r2a_lam1"] = pop_split
    cfg_ff = StepBConfig(
        tasks=("hand",),
        seeds=(0,),
        f_nom_steps=20,
        readout_steps=20,
        epochs_adapt=2,
        batch_size=8,
        run_sim_pytest=False,
        enable_preflight_fail_fast=True,
    )
    res_ff = run_step_b(tmp_path / "out_ff", cfg=cfg_ff, device=torch.device("cpu"), mock_bundle=mock_bundle_split)
    assert res_ff["verdict"] in ("PREFLIGHT_FAIL", "GATE0_NO_HEADROOM_CWM_BENCH", "KILL", "PASS")
    assert (tmp_path / "out_ff" / "plots" / "preflight_parity.png").is_file()
