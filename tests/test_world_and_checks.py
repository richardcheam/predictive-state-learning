import numpy as np
import pytest

from e01 import checks as C
from e01 import distractors as D
from e01 import inference as I
from e01 import world as W


def test_scripts_have_common_length_and_end_at_query():
    for L in W.LAYOUTS.values():
        T = max(len([a for a in W.build_script(L, n, 200) if a != W.DONE]) for n in L.paths)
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
        assert r["mismatches"] == 0


def test_leakage(S_hidden):
    r = C.leakage_audit(S_hidden)
    assert r["action_only_posterior_equals_prior"]
    assert r["structural"]["image_independent_of_mission"]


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
    assert m[:, :3].all()          # carried-key colour is visible in the final view
    assert not m[:, 3].all()       # tile colour under the agent is not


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
