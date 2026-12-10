import math

from e01 import analysis as A
from e01 import distractors as D
from e01 import inference as I


def test_witness_is_exact_and_matches_lower_bound(S_hidden):
    U = I.utility_tables(S_hidden, I.UTILITIES_OBS)
    o = I.oracles(S_hidden, U)
    _, dec = I.decisions_by_info_set(U, o["hist_keys"], S_hidden.R)
    dc = [dec[k] for k in o["hist_keys"]]
    sb = I.sequential_bounds(S_hidden, dc)
    cl = I.greedy_machine(S_hidden, dc)
    w = I.build_witness(S_hidden, sb, dc, cl)
    assert w["deterministic"] and w["exact"]
    assert max(sb["L"]) <= max(len(set(c.values())) for c in cl) <= max(sb["U"])


def test_terminal_requirements_hidden_vs_visible(S_hidden, S_visible):
    th = I.terminal_requirements(S_hidden, I.utility_tables(S_hidden, I.UTILITIES_OBS), I.oracles(S_hidden, I.utility_tables(S_hidden, I.UTILITIES_OBS)))
    tv = I.terminal_requirements(S_visible, I.utility_tables(S_visible, I.UTILITIES_OBS), I.oracles(S_visible, I.utility_tables(S_visible, I.UTILITIES_OBS)))
    assert th["R_term"] > 0 and tv["R_term"] == 0
    assert th["R_term0"] <= th["R_pred0_rel"]


def test_predictability_independent_of_demand():
    """Equal predictive information demand, different predictability (mean conditional entropy).

    By the chain rule the mean conditional entropy of a deterministic stream is H(S_0..S_T) / (T + 1): it counts how many
    distinct pasts exist, not how many distinct futures must be tracked. Four streams that share two tails have 2
    predictive classes but twice the entropy of two constant streams.
    """
    T, H = 29, 10
    two_const = (("cyc", (1,), 1), ("cyc", (0,), 1))
    four_pasts = (("end", (1, 0), 1), ("end", (2, 0), 1), ("end", (1, 1), 1), ("end", (2, 1), 1))
    n_a, _, _ = D.terminal_classes(two_const, T, H)
    n_b, _, _ = D.terminal_classes(four_pasts, T, H)
    assert n_a == n_b == 2
    assert abs(D.predictability(two_const, T) - 1 / (T + 1)) < 1e-12
    assert abs(D.predictability(four_pasts, T) - 2 / (T + 1)) < 1e-12


def test_demand_zero_for_constant_distractor():
    lib = (("cyc", (1,), 1),)
    assert D.terminal_classes(lib, 29, 10)[0] == 1


def test_distractor_classes_multiply_in_capacity_row():
    stats = dict(R_pred0_rel=5.0, R_pred_rel=5.0, R_term0=3.0, R_term=3.0, witness_bits=4, pred_sizes=[2] * 30, pred_L=[2] * 30, decision_L=[2] * 30)
    lib = (("cyc", (0, 1), 2),)
    r1, r2 = A.capacity_row(stats, lib, 1, 29), A.capacity_row(stats, lib, 2, 29)
    assert math.isclose(r2["D_dist"], 2 * r1["D_dist"])


def test_predictive_insufficiency_loss_detects_unrevealed_fact():
    """Constructed check of the diagnostic: a fact that is in the history but changes no future observation under any
    candidate, and that decides which candidate is better, must give V(pi) < V(h) = V(s)."""
    from types import SimpleNamespace
    import numpy as np
    R, K = 4, 2                                 # two scripts-free configs: z in {0, 1}, each twice (distinct histories)
    z = np.array([0, 1, 0, 1])
    obs = np.zeros((R, 2), dtype=np.uint64)
    obs[:, 1] = z + 7                           # the history shows z (so h identifies it) ...
    fut = np.zeros((R, K), dtype=np.uint64)     # ... but no candidate's future depends on z
    Y = np.zeros((R, K, 4), dtype=np.int8)
    Y[:, 0, 0] = z                              # candidate 0 pays off iff z = 1; candidate 1 iff z = 0
    Y[:, 1, 0] = 1 - z
    S = SimpleNamespace(R=R, K=K, T=1, actions=np.zeros((R, 1), dtype=np.int64), obs_keys=obs, fut=fut, Y=Y)
    U = np.stack([Y[:, :, 0].astype(np.int64)])
    o = I.oracles(S, U)
    assert o["V_s"] == o["V_h"] == 1
    assert o["V_pi"] < o["V_h"] and o["pred_insufficiency_loss"] > 0


def test_predictive_machine_is_exact_and_not_below_its_lower_bound(S_hidden):
    U = I.utility_tables(S_hidden, I.UTILITIES_OBS)
    o = I.oracles(S_hidden, U)
    pm = I.predictive_machine(S_hidden, o)
    assert pm["witness"]["deterministic"] and pm["witness"]["exact"]
    assert max(pm["L"]) <= max(pm["greedy"])
    # terminal predictive classes are a lower bound on the state count at T
    assert pm["greedy"][-1] == I.terminal_requirements(S_hidden, U, o)["n_pred_classes_rel"]


def test_distractor_stream_machine_is_exact_and_matches_terminal_classes():
    lib = (("cyc", (0, 1), 2), ("end", (2, 2, 1), 1))
    sizes, ok, _ = A.stream_machine_sizes(lib, 29, 10)
    assert ok and sizes[-1] == D.terminal_classes(lib, 29, 10)[0]


def test_coverage_counts_whole_bank_and_n_min_is_monotone(S_hidden):
    c1, c5 = A.coverage_arrays(S_hidden, 1), A.coverage_arrays(S_hidden, 5)
    assert c1["loc_frac"].shape == (S_hidden.R, S_hidden.K)
    assert (c1["loc_frac"] >= c5["loc_frac"]).all()
    assert (c1["chg_ok"] >= c5["chg_ok"]).all()


def test_eval_diversity_splits_are_unit_disjoint_and_replicas_not_counted(S_hidden):
    U = I.utility_tables(S_hidden, I.UTILITIES_OBS)
    o = I.oracles(S_hidden, U)
    rows = A.instance_attributes(S_hidden, U, o, list(I.UTILITIES_OBS))
    d = A.eval_diversity(S_hidden, rows)
    assert d["splits_disjoint"]
    assert d["units"] <= d["configs"] <= d["pairs"]
    assert d["decision_problems"] <= d["pairs"]
