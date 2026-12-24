from pathlib import Path
import sys, time, subprocess
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from q1 import digest, medoids, feedback, ranks, icp, integrate
from q1_result import compare
from q1_replay import exact
from make_startup import generate


def test_mask():
    x = np.arange(4, dtype=float)
    y = x.reshape(4, 1) + x
    scores = {
        k: y.copy()
        for k in [
            "P",
            "recent",
            "icp",
            "nominal",
            "energy",
            "hybrid",
            "persistence",
            "O",
        ]
    }
    scores["persistence"] *= 0
    scores["O"] *= -1
    r = compare(y, y < 1, scores, x, x < 1)
    assert r["choices"]["persistence"]["agreement"].mean() == 0.5
    assert r["choices"]["O"]["agreement"].mean() == 0
    assert not any(r["gates"].values())
    assert ranks([1, 1, 1, 1]).tolist() == [2.5] * 4


def test_medoid():
    c = np.zeros((100, 6, 6))
    with pytest.raises(AssertionError):
        medoids(c)
    for i in range(4):
        c[i * 25 : i * 25 + 25] = i / 4
    assert medoids(c) == [0, 25, 50, 75]
    dx, r = integrate(c[25], (1, 1))
    np.testing.assert_allclose(dx, 0.015)
    np.testing.assert_allclose(r.as_rotvec(), 0.075)


def test_servo():
    q = np.tile([0.0, 0, 0, 1], (4, 1))
    p = np.zeros((4, 3))
    v = feedback(
        dict(plug_pos=p, plug_quat=q, ee_pos=p, ee_quat=q),
        dict(goal_plug_pos=p + [0.01, 0, 0], goal_plug_quat=-q),
    )
    np.testing.assert_array_equal(v, np.tile([0.5, 0, 0, 0, 0, 0], (4, 1)))
    dp, _, _ = icp(np.eye(3).repeat(10, axis=0), np.eye(3))
    np.testing.assert_allclose(dp, 0, atol=1e-12)


def test_exact():
    x = np.zeros(4, dtype="f")
    exact({"x": digest(x)}, {"x": digest(x)}, 0)
    for y in (-x, x.astype(float), x.reshape(2, 2)):
        with pytest.raises(ValueError):
            exact({"x": digest(x)}, {"x": digest(y)}, 24)


def test_deadline(tmp_path):
    p = tmp_path / "script"
    p.write_text(
        generate(
            "us-central1-docker.pkg.dev/predictive-state-learning/psl-smolwam/contactworld@sha256:"
            + "1" * 64,
            q1=True,
        )
    )
    ref = "gs://predictive-state-learning-p1-artifacts/inputs/test.tar.gz#123"
    for secs, good in [(2640, True), (2700, False), (1900, False)]:
        result = subprocess.run(
            [
                "bash",
                str(p),
                "--validate-launch",
                "psl-cw-peg-q1-01",
                str(int(time.time() + secs)),
                ref,
                "1" * 64,
                ref,
                "2" * 64,
                "gpu",
            ]
        )
        assert (result.returncode == 0) == good


@pytest.mark.parametrize("allow", [True, False])
def test_session_gate(tmp_path, monkeypatch, allow):
    import json

    monkeypatch.syspath_prepend(str(Path(__file__).parent.parent / "smolwam"))
    import worker
    from q1 import PASSES

    for key, value in dict(
        WORK=str(tmp_path),
        RUN="psl-cw-peg-q1-test",
        IMAGE="test",
        BUCKET="gs://mock",
        DEADLINE=str(int(time.time() + 2640)),
        BUNDLE_SHA="sha",
    ).items():
        monkeypatch.setenv("P1_" + key, value)
    (tmp_path / "execution-manifest.json").write_text("{}")
    (tmp_path / "supervisor").mkdir()
    (tmp_path / "supervisor/bank.json").write_text(
        json.dumps(dict(passes=PASSES, protocol="test", source="mock"))
    )
    calls = []

    def execute(command, name, log, timeout):
        assert timeout <= 180
        calls.append(log.parent.name)
        assert command[-1] == "q1-" + calls[-1]
        (log.parent / "timing.json").write_text("{}")

    def gate(*args):
        assert calls == ["a", "aa"]
        if not allow:
            raise TimeoutError

    monkeypatch.setattr(worker, "run_container", execute)
    monkeypatch.setattr(
        worker,
        "stage",
        lambda *a, **kw: {"bytes": 100, "generation": "1", "sha256": "x"},
    )
    monkeypatch.setattr(worker.subprocess, "check_output", lambda *a, **kw: "mock")
    monkeypatch.setattr(worker, "wait_for_release", gate)
    if allow:
        worker.main()
    else:
        with pytest.raises(TimeoutError):
            worker.main()
    assert calls == (PASSES if allow else PASSES[:2])


def test_impedance_audit(tmp_path):
    from q1_replay import controller_gains

    cfg = dict(joint_prop_gains=None, joint_deriv_gains=None, wrench_prop_gains=None)
    for group, width in (("task", 6), ("gripper", 2)):
        for mode in ("prop", "deriv"):
            cfg[f"{group}_{mode}_gains"] = np.ones((4, width))
    values = controller_gains(cfg, np.asarray)
    np.savez(tmp_path / "audit.npz", **values)
    with np.load(tmp_path / "audit.npz", allow_pickle=False) as saved:
        assert len(saved.files) == 7
        for k in values:
            assert digest(saved[k]) == digest(values[k])
    for key, bad in [
        ("joint_prop_gains", 0),
        ("task_prop_gains", None),
        ("task_deriv_gains", np.full((4, 6), np.nan)),
        ("gripper_prop_gains", np.zeros((4, 1))),
        ("other_gains", None),
    ]:
        with pytest.raises(AssertionError):
            controller_gains({**cfg, key: bad}, np.asarray)
