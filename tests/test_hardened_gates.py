"""Negative regression tests: every hardened gate must FAIL on a deliberately introduced violation."""
import copy
import dataclasses
import json
import os

import numpy as np
import pytest

from e01 import checks as C
from e01 import report as R
from e01 import world as W

LAYOUTS = list(W.LAYOUTS.values())


# ---------------- gate 1: production path and source-state preservation ----------------

def _bank():
    return W.structured_bank()[::17]


@pytest.mark.parametrize("name,mutate", [
    ("step", lambda env: env.step(W.FORWARD)),
    ("rng", lambda env: env.np_random.random()),
    ("carry", lambda env: setattr(env, "carrying", None) or env.grid.set(1, 1, None)),
    ("stepcount", lambda env: setattr(env, "step_count", env.step_count + 1)),
])
def test_gate1_detects_source_state_mutation(name, mutate):
    def bad_runner(env_q, seq):
        mutate(env_q)
        return W.run_candidate(env_q, seq)
    bad_runner.__name__ = "bad_runner"
    r = C.replay_audit(W.HIDDEN, _bank(), list(W.HIDDEN.paths), n=6, seed=3, runner=bad_runner)
    assert r["source_state_violations"] > 0


def test_gate1_detects_wrong_outputs():
    def wrong(env_q, seq):
        imgs, feats, loc, chg = W.run_candidate(env_q, seq)
        return imgs, tuple(1 - f for f in feats), loc, chg
    assert C.replay_audit(W.HIDDEN, _bank(), list(W.HIDDEN.paths), n=6, runner=wrong)["mismatches"] > 0


def test_gate1_detects_corrupted_chg():
    def bad(env_q, seq):
        imgs, feats, loc, chg = W.run_candidate(env_q, seq)
        return imgs, feats, loc, [not c for c in chg]
    bad.__name__ = "bad_chg"
    assert C.replay_audit(W.HIDDEN, _bank(), list(W.HIDDEN.paths), n=6, runner=bad)["mismatches"] > 0


def test_gate1_detects_mission_and_attribute_mutation():
    def bad(env_q, seq):
        env_q.mission = "changed"
        return W.run_candidate(env_q, seq)
    bad.__name__ = "bad_mission"
    assert C.replay_audit(W.HIDDEN, _bank(), list(W.HIDDEN.paths), n=4, runner=bad)["source_state_violations"] > 0

    def bad2(env_q, seq):
        env_q.extra_attr = 1
        return W.run_candidate(env_q, seq)
    bad2.__name__ = "bad_attr"
    assert C.replay_audit(W.HIDDEN, _bank(), list(W.HIDDEN.paths), n=4, runner=bad2)["source_state_violations"] > 0


def test_gate1_passes_on_production_path():
    r = C.replay_audit(W.HIDDEN, _bank(), list(W.HIDDEN.paths), n=8)
    assert r["source_state_violations"] == 0 and r["mismatches"] == 0 and r["production_path"] == "run_candidate"


# ---------------- gate 4: interface audit is fail-capable ----------------

def _flag(fn):
    r = C.observation_interface_audit(LAYOUTS, agent_obs=fn, n=4)
    return {k: v for k, v in r.items() if k.endswith("_ok")}


def test_gate4_clean_interface_passes():
    assert all(_flag(W.agent_observation).values())


def _with(fn):
    def f(env):
        im = env.image().copy()
        fn(env, im)
        return im
    return f


@pytest.mark.parametrize("label,leak,flag", [
    ("dict", lambda env: env.gen_obs(), "shape_ok"),
    ("direction", _with(lambda env, im: im.__setitem__((0, 0, 2), env.agent_dir)), "alphabet_ok"),
    ("x-coordinate", _with(lambda env, im: im.__setitem__((0, 0, 1), int(env.agent_pos[0]))), "rotation_ok"),
    ("step-count", _with(lambda env, im: im.__setitem__((0, 0, 1), env.step_count % 5)), "view_only_ok"),
    ("hidden-key-colour", _with(lambda env, im: im.__setitem__((0, 0, 1), W.KEY_COLOURS.index(env.z[0]))), "hidden_state_ok"),
    ("hidden-tile-colour", _with(lambda env, im: im.__setitem__((0, 0, 1), W.TILE_COLOURS.index(env.z[2]))), "hidden_state_ok"),
    ("step-count-mod-17", _with(lambda env, im: im.__setitem__((0, 0, 1), env.step_count % 17)), "view_only_ok"),
])
def test_gate4_detects_leaks(label, leak, flag):
    fn = leak if label == "dict" else leak
    assert not _flag(fn)[flag], label


def test_gate4_detects_leaky_support(S_hidden):
    leaky = dataclasses.replace(S_hidden, actions=S_hidden.actions.copy())
    for i, c in enumerate(leaky.configs):  # the exploration actions depend on a hidden factor
        leaky.actions[i, 0] = W.KEY_COLOURS.index(c[1])
    assert not C.leakage_audit(leaky)["action_only_posterior_equals_prior"]


# ---------------- gates 1, 2, 4, 6, 9: the evaluator itself ----------------

RESULTS = os.path.join(os.path.dirname(__file__), "..", "research", "experiments", "E01", "m1", "results.json")


def _ledger(r):
    row = lambda cat, cpu: dict(category=cat, exit_code=0, wall_seconds=cpu, user_cpu_seconds=cpu * 0.99, system_cpu_seconds=cpu * 0.01,
                                commit=r["meta"]["commit"], tree_clean=True, output_file="pytest.txt")
    cpu = r["resources"]["cpu_seconds"]
    rows = [row("production", cpu), row("verification", 200.0)]
    return dict(entries=2, wall_seconds=cpu + 200, cpu_seconds=cpu + 200, rows=rows, prior_estimate_cpu_seconds=7000,
                by_category={"production": {}, "verification": {}})


@pytest.fixture(scope="module")
def results():
    if not os.path.exists(RESULTS):
        pytest.skip("results.json not generated yet")
    return json.load(open(RESULTS))


def _status(r, k, led=None):
    return R.evaluate(r, led or _ledger(r))[k]["status"]


def test_evaluator_baseline_is_consistent(results):
    g = R.evaluate(results, _ledger(results))
    assert all(g[k]["status"] == "PASS" for k in (1, 2, 3, 4, 6, 8, 9)), {k: v["status"] for k, v in g.items()}


def _tamper(results, fn):
    r = copy.deepcopy(results)
    fn(r)
    return r


@pytest.mark.parametrize("gate,fn", [
    (1, lambda r: r["replay"]["A"].__setitem__("source_state_violations", 1)),
    (1, lambda r: r["replay"]["A"].__setitem__("production_path", "private_copy")),
    (2, lambda r: r["product_audits"][0]["predictive_product_machine"].__setitem__("exact", False)),
    (2, lambda r: r["product_audits"][1]["pred_classes"].__setitem__("brute", 1)),
    (2, lambda r: [pa.__setitem__("m", 1) for pa in r["product_audits"]]),
    (2, lambda r: [pa.__setitem__("layout", "A") for pa in r["product_audits"]]),
    (4, lambda r: r["leakage"]["hidden"]["structural"].__setitem__("rotation_ok", False)),
    (4, lambda r: r["leakage"]["visible"]["structural"].__setitem__("shape_ok", False)),
    (4, lambda r: r["leakage"]["hidden"].__setitem__("action_only_posterior_equals_prior", False)),
    (6, lambda r: r["capacity"]["rows"][0].__setitem__("B_free", r["capacity"]["rows"][0]["B_free"] - 1)),
    (6, lambda r: r["capacity"]["rows"][0].__setitem__("B_bind_range", [r["capacity"]["rows"][0]["B_bind_range"][0], r["capacity"]["rows"][0]["B_bind_range"][1] + 1])),
    (6, lambda r: r["capacity"]["rows"][0].__setitem__("rel_sizes", [1] * len(r["capacity"]["rows"][0]["rel_sizes"]))),
    (6, lambda r: r["hidden"]["sequential"]["witness"].__setitem__("bits", 1)),
    (6, lambda r: r["hidden"]["sequential_predictive"]["witness"].__setitem__("exact", False)),
    (6, lambda r: r["product_audits"][2]["predictive_product_machine"].__setitem__("within_bound", False)),
    (6, lambda r: r["capacity"]["rows"][3].__setitem__("distractor_machine_verified", False)),
])
def test_evaluator_fails_on_tampered_results(results, gate, fn):
    assert _status(_tamper(results, fn), gate) != "PASS"


def test_gate9_is_fail_capable(results):
    led = _ledger(results)
    no_tests = dict(led, rows=led["rows"][:1], by_category={"production": {}})
    assert _status(results, 9, no_tests) == "FAIL"
    over = dict(led, cpu_seconds=13 * 3600)
    assert _status(results, 9, over) == "FAIL"
    no_prior = dict(led, prior_estimate_cpu_seconds=None)
    assert _status(results, 9, no_prior) == "FAIL"
    wrong_commit = copy.deepcopy(led)
    wrong_commit["rows"][0]["commit"] = "deadbeef"
    assert _status(results, 9, wrong_commit) == "FAIL"
    mismatch = copy.deepcopy(led)
    mismatch["rows"][0]["user_cpu_seconds"] *= 2
    assert _status(results, 9, mismatch) == "FAIL"
    assert _status(_tamper(results, lambda r: r["meta"].__setitem__("tree_clean", False)), 9) == "FAIL"
    assert _status(_tamper(results, lambda r: r["meta"]["packages"].__setitem__("torch", "2.0")), 9) == "FAIL"


def test_gate9_requires_real_test_status_and_matching_commit(results):
    led = _ledger(results)
    bad_status = copy.deepcopy(led)
    bad_status["rows"][1]["exit_code"] = 1
    assert _status(results, 9, bad_status) == "FAIL"
    piped = copy.deepcopy(led)
    del piped["rows"][1]["output_file"]            # a shell-pipeline run has no recorded own-status output
    assert _status(results, 9, piped) == "FAIL"
    other = copy.deepcopy(led)
    other["rows"][1]["commit"] = "0" * 40           # tests ran at a different commit than the source
    assert _status(results, 9, other) == "FAIL"


def test_account_records_the_commands_own_exit_status(tmp_path):
    import json as _json
    import subprocess
    import sys
    from e01 import account
    led = str(tmp_path / "l.jsonl")
    code = account.run(led, "t", "verification", [sys.executable, "-c", "import sys; print('x'); sys.exit(3)"], output=str(tmp_path / "o.txt"))
    assert code == 3 and _json.loads(open(led).read())["exit_code"] == 3 and "x" in open(tmp_path / "o.txt").read()
