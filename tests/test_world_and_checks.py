import numpy as np
import pytest

from e01 import checks as C
from e01 import distractors as D
from e01 import inference as I
from e01 import world as W


def test_scripts_have_common_length_and_end_at_query():
    for L in W.LAYOUTS.values():
        T = W.script_length(L)
        for n in L.paths:
            s = W.build_script(L, n, T)
            assert len(s) == T
            env, _ = W.explore(L, ("red", "blue", "red", "red"), s)
            assert env.carrying is None
            assert env.agent_dir == L.final_dir


def test_observation_is_egocentric_image_only():
    env = W.make_env(W.HIDDEN, ("red", "blue", "red", "red"))
    img = env.image()
    assert isinstance(img, np.ndarray) and img.shape == (7, 7, 3)
    assert {"mission", "direction"} <= set(env.gen_obs())  # present in the simulator, not exposed to the agent


def test_far_row_unseen_so_overlay_occludes_nothing(S_hidden, S_visible):
    for S in (S_hidden, S_visible):  # build_support asserts this for every exploration and candidate image
        assert S.R > 0


def test_replay_gate(small_bank):
    for L in W.LAYOUTS.values():
        r = C.replay_audit(L, small_bank, list(L.paths), n=30, seed=1)
        assert r["mismatches"] == 0 and r["source_state_violations"] == 0


def test_leakage(S_hidden):
    r = C.leakage_audit(S_hidden)
    assert r["action_only_posterior_equals_prior"]
    assert all(r["structural"][k] for k in ("shape_ok", "alphabet_ok", "view_only_ok", "hidden_state_ok", "rotation_ok"))


def test_oracle_ordering_and_controls(S_hidden, S_visible):
    for S, evm_positive in ((S_hidden, True), (S_visible, False)):
        o = I.oracles(S, I.utility_tables(S, I.UTILITIES_OBS))
        assert o["V_s"] >= o["V_h"] >= o["V_o"]
        assert (o["EVM"] > 0) == evm_positive
        assert o["pred_insufficiency_loss"] == 0


def test_bank_is_goal_and_state_independent():
    bank = W.structured_bank()
    assert all(len(s) == W.H for s in bank) and len(set(bank)) == len(bank)
    assert all(a in W.CANDIDATE_ALPHABET for s in bank for a in s)


def test_strict_measurability_of_carry_features(S_hidden):
    m = I.strict_measurability(S_hidden)
    assert m[:, :4].all()          # carried-key colour is visible in the final view
    assert not m[:, 4].all()       # tile colour under the agent is not


def test_product_audit_matches_brute_force(small_bank):
    cols = list(range(0, len(small_bank), 3))
    lib = (("cyc", (0, 1), 2), ("end", (2, 2, 1), 1))
    r = C.product_audit(W.HIDDEN, small_bank, cols, lib, m=1)
    assert r["posterior_mismatches"] == 0
    assert r["obs"]["equal"] and r["state"]["equal"]
    assert r["pred_classes"]["brute"] == r["pred_classes"]["factorised"]
    assert r["pred_classes"]["brute_with_oT"] == r["pred_classes"]["factorised_with_oT"]
    assert r["decision_classes"]["product"] == r["decision_classes"]["relevant_only"]
    assert r["sequential"]["equal"]
    assert r["witness"]["product"]["exact"] and r["witness"]["product"]["deterministic"]
    assert r["witness"]["relevant"]["exact"]
    pm = r["predictive_product_machine"]
    assert pm["deterministic"] and pm["exact"] and pm["within_bound"] and pm["terminal_equals_brute_force_classes"]


def test_every_hidden_layout_is_reachable_and_informative():
    bank = W.structured_bank()
    for L in W.HIDDEN_LAYOUTS:
        S = I.build_support(L, bank[::7] + [b for b in bank if b[-1] == W.PICKUP and b[0] == W.LEFT][:40])
        assert S.Y[:, :, :4].any(), L.name                      # some candidate picks up some key
        assert len({tuple(y) for y in S.Y.reshape(-1, S.Y.shape[-1])}) >= 5


def test_rgb_pipeline_matches_minigrid_and_has_no_collisions():
    r = C.rgb_check(list(W.LAYOUTS.values()), (("cyc", (0, 1), 2),), n_cfg=3)
    assert r["wrapper_equal"] == r["wrapper_checked"] > 0
    assert r["collisions"] == 0
    assert r["tile_level"]["non_agent"]["min_differing_pixels"] >= 8
    assert r["tile_level"]["agent_cell"]["min_differing_pixels"] >= 8
