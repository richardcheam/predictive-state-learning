"""Specific regressions for the fixed branching, ledger and replay contracts."""

import json
from types import SimpleNamespace
import time

import numpy as np
import pytest

import branching
from branching_plan import manifest, summarize


class Forecast:
    def __init__(self):
        self.array = np.zeros((2, 16, 28, 28), dtype=np.float32)
        self.shape = self.array.shape

    def isfinite(self):
        return np.isfinite(self.array)

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.array


class Environment:
    def __init__(self, early=False):
        self.count = 0
        self.x = 0.0
        self.early = early
        robot = SimpleNamespace(controller=SimpleNamespace(
            name="OSC_POSE", use_delta=True, use_ori=True, impedance_mode="fixed", control_dim=6,
            input_min=-np.ones(6), input_max=np.ones(6),
            output_min=-np.ones(6), output_max=np.ones(6)),
            robot_model=SimpleNamespace(contact_geoms=["robot"]),
            gripper=SimpleNamespace(contact_geoms=["finger"]))
        self.env = SimpleNamespace(robots=[robot], action_spec=(-np.ones(7), np.ones(7)),
                                   parsed_problem={"goal_state": branching_terms()},
                                   _eval_predicate=self.predicate)
        data = SimpleNamespace(qacc_warmstart=np.zeros(1), ctrl=np.zeros(1), act=np.zeros(0),
                               ncon=1, contact=[SimpleNamespace(geom1=0, geom2=1)])
        self.sim = SimpleNamespace(data=data,
            model=SimpleNamespace(ngeom=2, geom_id2name=lambda i: ["robot", "white_cabinet_1_door"][i]),
            get_state=lambda: np.array([self.count, self.x]))

    def predicate(self, term):
        return self.count > 10 if term[0] == "in" else self.x >= (.20 if self.early else 20)

    def check_success(self):
        return all(self.predicate(t) for t in branching_terms())

    def reset(self):
        pass

    def set_init_state(self, state):
        return self.observation()

    def observation(self):
        image = np.zeros((256, 256, 3), dtype=np.uint8)
        image[0, 0] = 128
        return dict(wrist_image=image, primary_image=image, proprio=np.full(9, self.x))

    def step(self, action):
        self.x += action[0]
        self.count += 1
        return self.observation(), 0, self.check_success(), {}

    def close(self):
        pass


def branching_terms():
    return [("close", "white_cabinet_1_bottom_region"),
            ("in", "akita_black_bowl_1", "white_cabinet_1_bottom_region")]


class Policy:
    def __init__(self):
        self.forecasts = 0

    def predict_action(self, observation, instruction, return_future=False):
        actions = np.tile([.1, 0, 0, .04, 0, 0, -1.], (16, 1))
        if return_future:
            self.forecasts += 1
            return actions, Forecast()
        return actions


def test_composed_branching_preserves_commands_and_forecast(tmp_path, monkeypatch):
    monkeypatch.setattr(branching, "diagnostic", lambda env, term: {"probe": 1})
    plan = manifest()
    policy = Policy()
    result = branching.run_trial(plan, 3, 9, np.zeros(2), lambda: (Environment(), "task"),
        lambda obs: obs, lambda seed: None, lambda: [0, 0, 0, 0, 0, 0, -1], policy, tmp_path,
        time.time() + 60, integrity=True)
    assert result["anchor"] == 32
    assert result["integrity"] == "passed"
    assert result["status"] == "completed"
    assert result["actions_attempted"] == 4 * (10 + 32 + 128)
    assert result["logical_queries"] == {"discovery": 2, "native": 8, "attenuated": 8, "replan": 9}
    timings = result["timing"]
    assert timings["native"]["model_calls"] == 8
    assert timings["attenuated"]["model_calls"] == 7
    assert timings["replan"]["model_calls"] == 8
    assert timings["attenuated"]["cached_anchor_uses"] == timings["replan"]["cached_anchor_uses"] == 1
    assert timings["native"]["cached_anchor_uses"] == timings["integrity"]["model_calls"] == 0
    assert timings["native"]["prefix_replay_seconds"] == 0
    assert timings["attenuated"]["prefix_replay_seconds"] > 0
    assert timings["replan"]["reset_seconds"] > 0
    assert timings["native"]["execution_seconds"] > 0
    assert timings["discovery"]["settling_seconds"] > 0
    assert timings["integrity"]["prefix_replay_seconds"] > 0

    records = [json.loads(line) for line in (tmp_path / "actions.jsonl").read_text().splitlines()]
    assert len(records) == result["actions_attempted"]
    assert sum(r["phase"].endswith("_settle") for r in records) == 40
    native = [r["action"] for r in records if r["phase"] == "native"][:16]
    changed = [r["action"] for r in records if r["phase"] == "attenuated"][:16]
    assert np.allclose(np.array(changed)[:, :3], np.array(native)[:, :3] * .75)
    assert np.array_equal(np.array(changed)[:, 3:], np.array(native)[:, 3:])
    assert policy.forecasts == 1
    assert np.array_equal(np.load(tmp_path / "native_forecast.npz")["actions"], native)
    assert np.load(tmp_path / "native_forecast_endpoint.npz")["action"] == 48


def test_retains_early_terminal_without_branching(tmp_path, monkeypatch):
    monkeypatch.setattr(branching, "diagnostic", lambda env, term: {})
    policy = Policy()
    result = branching.run_trial(manifest(), 3, 9, np.zeros(2), lambda: (Environment(early=True), "task"),
        lambda obs: obs, lambda seed: None, lambda: [0, 0, 0, 0, 0, 0, -1], policy, tmp_path,
        time.time() + 60, integrity=True)
    assert result["status"] == "terminal_before_anchor"
    assert result["actions_attempted"] == 12
    assert not result["branches"]
    assert policy.forecasts == 0


def test_out_of_bounds_and_bad_neutral_fail_closed(tmp_path):
    env = Environment()
    bounds = branching.controller_bounds(env)
    with pytest.raises(ValueError, match="clipping"):
        branching.attenuate([[1.1, 0, 0, 0, 0, 0, -1]], .75, bounds)
    env.env.robots[0].controller.output_min[0] = -.1
    with pytest.raises(ValueError, match="zero translation"):
        branching.controller_bounds(env)
    path = tmp_path / "journal"
    ledger = branching.ActionLedger(path, 1, 5, now=lambda: 0)
    with path.open("x") as stream:
        action = np.zeros(7)
        ledger.use(stream, "first", action)
        with pytest.raises(TimeoutError):
            ledger.use(stream, "second", action)


def test_same_budget_gate_does_not_count_feedback_wins():
    rows = [dict(task=t, status="completed", branches={
        "native": {"success": i == 0}, "attenuated": {"success": i == 1},
        "replan": {"success": True},
    }) for t in (3, 4) for i in range(3)]
    result = summarize(rows, manifest()["gate"])
    assert result["headroom_pass"]
    assert result["contrasts"]["attenuated"]["native_wins"] == 2
    assert result["contrasts"]["replan"]["alternative_wins"] == 4
    for row in rows:
        row["branches"]["attenuated"] = row["branches"]["native"]
    assert not summarize(rows, manifest()["gate"])["headroom_pass"]


def test_camera_mismatch_rejects_replay():
    snap = dict(truth=[False, True], done=False, state=[1.0], proprio=[0], camera_sha256=["a", "b"])
    with pytest.raises(ValueError, match="exact-camera"):
        branching.compare(snap, dict(snap, camera_sha256=["a", "c"]), manifest()["replay"])


@pytest.mark.parametrize("release,gpu", [(True, "L4"), (False, "L4"), (True, "G4"), (True, "G4 mismatch")])
def test_supervisor_restores_artifacts_before_releasing_cases(tmp_path, monkeypatch, release, gpu):
    import branching_job
    import graphics
    from driver import write_json

    plan = manifest()
    target = tmp_path / "durable"
    target.mkdir()
    launch = tmp_path / "launch.json"
    write_json(launch, {"run_id": "psl-branch-test"})
    args = SimpleNamespace(image=plan["image"], deadline=time.time() + 2600,
                           run_id="psl-branch-test", out=tmp_path / "result",
                           manifest=launch, target=str(target))
    monkeypatch.setattr(graphics, "diagnose", lambda *a, **k: ())
    monkeypatch.setattr(branching_job, "worker_command", lambda *a: ("fixture", a[6:]))
    called = []
    alternate = gpu != "L4"
    if alternate:
        reference = dict(suite="libero_10", task=3, trial=0, seed=195, steps_including_settle=530,
                         state_sha256="state", selected_state_sha256="selected", success=False,
                         termination="step_limit", model_calls=33, actions=[[0] * 7 for _ in range(520)])
        args.branching_g4_reference = tmp_path / "engineering.json"
        write_json(args.branching_g4_reference, reference)
        monkeypatch.setattr(branching_job, "L4_ANCHOR_SHA256",
                            branching.sha(args.branching_g4_reference.read_bytes()))

        def run_anchor(*_, **kwargs):
            location = _[2]
            assert kwargs["p2_control"]
            observed = dict(reference)
            if gpu == "G4 mismatch":
                observed["actions"] = [[0.001] * 7, *reference["actions"][1:]]
            write_json(location / "episode.json", observed)

        monkeypatch.setattr(branching_job, "run_case", run_anchor)

    def fixture(command, name, log, timeout):
        location = log.parent
        if "--verify-only" in command:
            write_json(location / "branching-pins.json",
                       dict(manifest_sha256=branching.MANIFEST_SHA256, cases=plan["cases"]))
        else:
            assert called == ["independent restore"]
            task = int(command[command.index("--task") + 1])
            trial = int(command[command.index("--trial") + 1])
            write_json(location / "trial.json", dict(task=task, trial=trial, status="anchor_unreached",
                       actions_attempted=1, state_sha256=plan["tasks"][str(task)]["selected"][str(trial)]))
            (location / "actions.jsonl").write_text("{}\n")

    def restore(location, receipt):
        assert (target / "preflight.tar.gz").exists()
        assert receipt["sha256"] == branching.sha((target / "preflight.tar.gz").read_bytes())
        if alternate:
            assert (location / "g4-parity.json").is_file()
            assert (target / "g4-engineering-anchor.receipt.json").is_file()
        if not release:
            raise TimeoutError("no release")
        called.append("independent restore")

    monkeypatch.setattr(branching_job, "run_container", fixture)
    run = lambda: branching_job.execute_branching(args, "model", "vae", "assets", lambda *a: None, restore)
    if gpu == "G4 mismatch":
        with pytest.raises(ValueError, match="action parity failed"):
            run()
        assert not list(target.glob("libero*.tar.gz"))
        assert (target / "g4-engineering-anchor.receipt.json").is_file()
        assert not (target / "preflight.receipt.json").exists()
    elif release:
        run()
        assert len(list(target.glob("libero*trial.json"))) == 0  # bundled exclusively
        assert len(list(target.glob("libero*.tar.gz"))) == 16
    else:
        with pytest.raises(TimeoutError, match="no release"):
            run()
        assert not list(target.glob("libero*.tar.gz"))
    summary = json.loads((args.out / "metadata/summary.json").read_text())
    assert len(summary["cases"]) == 8
    expected = 48 if release and gpu != "G4 mismatch" else 40
    assert summary["action_upper_charge"] == expected + (530 if alternate else 0)
    assert not summary["headroom_pass"]
    assert (target / "final.receipt.json").exists()


def test_branching_bootstrap_rejects_long_deadline_and_unpinned_inputs():
    from pathlib import Path
    import subprocess

    plan = manifest()
    now = int(time.time())
    script = Path(__file__).with_name("cos_startup.sh")
    prefix = ["bash", str(script), "--validate-launch", "psl-branch-fixture"]
    bundle = "gs://predictive-state-learning-p1-artifacts/inputs/branch-fixture/supervisor.tar.gz#1"
    base = [bundle, "a" * 64, plan["inputs"], plan["inputs_sha256"], "branching"]
    assert subprocess.run([*prefix, str(now + 2630), *base], check=False).returncode == 0
    assert subprocess.run([*prefix, str(now + 2700), *base], check=False).returncode != 0
    base[2] += "1"
    assert subprocess.run([*prefix, str(now + 2630), *base], check=False).returncode != 0


def test_interrupted_case_reserves_full_action_allowance_and_recovers(tmp_path, monkeypatch):
    import branching_job
    import graphics
    from driver import write_json

    plan = manifest()
    target = tmp_path / "durable"
    target.mkdir()
    launch = tmp_path / "launch.json"
    write_json(launch, {"run_id": "psl-branch-timeout"})
    args = SimpleNamespace(image=plan["image"], deadline=time.time() + 2600,
                           run_id="psl-branch-timeout", out=tmp_path / "result",
                           manifest=launch, target=str(target))
    monkeypatch.setattr(graphics, "diagnose", lambda *a, **k: ())
    monkeypatch.setattr(branching_job, "worker_command", lambda *a: ("fixture", a[6:]))

    def fixture(command, name, log, timeout):
        if "--verify-only" in command:
            write_json(log.parent / "branching-pins.json",
                       dict(manifest_sha256=branching.MANIFEST_SHA256, cases=plan["cases"]))
        else:
            (log.parent / "actions.jsonl").write_text("{}\n")
            raise TimeoutError("case timeout")

    monkeypatch.setattr(branching_job, "run_container", fixture)
    with pytest.raises(TimeoutError, match="case timeout"):
        branching_job.execute_branching(args, "model", "vae", "assets", lambda *a: None, lambda *a: None)
    summary = json.loads((args.out / "metadata/summary.json").read_text())
    assert summary["action_upper_charge"] == 40 + 4 * (10 + 256 + 128)
    assert [case["status"] for case in summary["cases"]] == ["interrupted"] + ["unattempted"] * 7
    assert (target / "libero_10-3-9.receipt.json").exists()
    assert (target / "final.receipt.json").exists()
