import os
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
import recorder as rec


@pytest.fixture
def capture(tmp_path, monkeypatch):
    monkeypatch.setenv("TACO_CAPTURE", str(tmp_path))
    return tmp_path


def element():
    image = np.arange(48, dtype=np.uint8).reshape(4, 4, 3)
    return dict(
        image=image,
        wrist_image=image,
        state=np.arange(7),
        prompt="fixture",
        tactile_marker_motion=np.zeros((9, 440, 2)),
    )


def test_chunks(capture):
    e = element()
    a = np.arange(650, dtype=np.float32).reshape(50, 13)
    for k in (0, 5):
        t = rec.request(k, e)
        rec.response(k, t, a)
    rec.save("admission", 0, observation=0, decision=0, accepted=True)
    rec.save("admission", 1, observation=5, decision=8, accepted=False)
    rec.before(0, 0, a[0], a[1], a[1])
    np.testing.assert_array_equal(a.ravel(), np.arange(650))
    a[:] = 0
    with np.load(capture / "000-command.npz", allow_pickle=False) as row:
        np.testing.assert_array_equal(row["executed"], np.arange(13, 26))
    with pytest.raises(FileExistsError):
        rec.before(0, 0, a[0], a[1], a[1])
    with pytest.raises(ValueError):
        rec.before(300, 0, a[0], a[1], a[1])


def test_boundary(capture):
    p = dict(
        eef_pose=np.zeros((1, 7)),
        gripper_pos=np.zeros((1, 1)),
        gripper_net_force=np.zeros((1, 1, 2, 3)),
        gripper_marker_motion=np.zeros((1, 2, 2, 220, 2)),
        arm_joint_pos=np.zeros((1, 6)),
    )
    poses = {
        f"target_object_{i}": dict(pos=[1, 2, 3], quat_wxyz=[1, 0, 0, 0])
        for i in range(1, 5)
    }
    env = SimpleNamespace(
        unwrapped=SimpleNamespace(sim=SimpleNamespace(current_time=0.05))
    )
    rec.boundary(1, env, dict(policy=p), poses, truncated=True)
    with np.load(capture / "001-boundary.npz", allow_pickle=False) as row:
        assert row["truncated"] and not row["terminal"]
        assert row["gripper_net_force"].shape == (1, 2, 3)
    del poses["target_object_4"]
    with pytest.raises(ValueError):
        rec.boundary(2, env, dict(policy=p), poses)


def test_faults(capture):
    e = element()
    e["tactile_marker_motion"] = np.zeros((9, 198, 2))
    with pytest.raises(ValueError):
        rec.request(0, e)
    with pytest.raises(ValueError):
        rec.response(0, 0, np.full((50, 13), np.nan))
    with pytest.raises(ValueError):
        rec.response(0, 0, np.zeros((50, 7)))
    with pytest.raises(ValueError):
        rec.patch(b"wrong source")
    assert not list(capture.glob("*.npz"))


def test_hooks():
    if "TACO_CLIENT" not in os.environ:
        pytest.skip("requires private pinned source")
    src = Path(os.environ["TACO_CLIENT"]).read_bytes()
    result = rec.patch(src)
    stripped = "".join(
        line
        for line in result.splitlines(True)
        if not line.strip().startswith(
            (
                "trace.",
                "started_ns = trace.",
                "import recorder as trace",
                "trace_fused = ",
            )
        )
    )
    assert stripped.encode() == src
    assert (
        result.index("started_ns = trace.")
        < result.index("actions = np.asarray(self.client.infer")
        < result.index("trace.response")
    )
    assert (
        result.index("trace.before")
        < result.index("= env.step(action[i]")
        < result.index("trace.boundary(total_steps_taken")
    )


def test_physical_readout():
    from audit import forces, placed

    assert forces([0.0, 0.0, 3.0, 0.0, 0.0, -2.0]) == (4, 1, 1)
    assert forces(np.zeros(6)) == (0, 0, 0)
    scene = {
        "objects": {
            "b": {"placement_xy_bounds": [[-1, -1], [1, 1]]},
            "d": {"initial_region": "r"},
        },
        "regions": {
            "r": {
                "pose_range": {
                    k: [0, 0] for k in ("x", "y", "z", "roll", "pitch", "yaw")
                }
            }
        },
    }
    goal = dict(
        ref_obj="o",
        target="b",
        height_threshold=0.06,
        unchanged_objects=["d"],
        position_tolerance=0.02,
        orientation_tolerance=0.26,
    )
    data = {k: np.array([0.0, 0, 0, 1, 0, 0, 0]) for k in ("o", "b", "d")}
    assert placed(scene, goal, data)
    data["o"][2] = -0.06
    assert not placed(scene, goal, data)
    data["o"][2] = 0
    data["d"][0] = 0.021
    assert not placed(scene, goal, data)


def test_complete_offline_fixture(capture):
    if "TACO_GOALS" not in os.environ:
        pytest.skip("requires private pinned goal definitions")
    from audit import audit
    from scipy.spatial.transform import Rotation
    import json

    path = Path(os.environ["TACO_GOALS"])
    config = json.loads(path.read_text())
    scene = config["scene"]
    pose = dict(pos=[0, 0, 0], quat_wxyz=[1, 0, 0, 0])
    poses = {"target_object_1": pose, "target_object_4": pose}
    for name in ("target_object_2", "target_object_3"):
        region = scene["objects"][name]["initial_region"]
        spec = scene["regions"][region]["pose_range"]
        xyzrpy = [np.mean(spec[k]) for k in ("x", "y", "z", "roll", "pitch", "yaw")]
        poses[name] = dict(
            pos=xyzrpy[:3],
            quat_wxyz=np.roll(Rotation.from_euler("xyz", xyzrpy[3:]).as_quat(), 1),
        )
    p = dict(
        eef_pose=np.zeros((1, 7)),
        gripper_pos=np.zeros((1, 1)),
        gripper_net_force=np.zeros((1, 1, 2, 3)),
        gripper_marker_motion=np.zeros((1, 2, 2, 220, 2)),
        arm_joint_pos=np.zeros((1, 7)),
    )
    env = SimpleNamespace(
        unwrapped=SimpleNamespace(sim=SimpleNamespace(current_time=0))
    )
    e = element()
    e["prompt"] = config["tasks"][0]["language_instruction"]
    t = rec.request(0, e)
    a = np.ones((50, 13))
    rec.response(0, t, a)
    rec.boundary(0, env, dict(policy=p), poses)
    for i in range(8):
        rec.before(i, 0, a[i], a[i], a[i])
        env.unwrapped.sim.current_time += 0.05
        rec.boundary(i + 1, env, dict(policy=p), poses)
        rec.save("score", i + 1, streak=i + 1)
    assert audit(capture, path, 0)[-1]["streak"] == 8
    with pytest.raises(ValueError):
        audit(capture, path, 1)


def test_integrity(tmp_path):
    import inputs, hashlib

    (tmp_path / "fixture").write_bytes(b"abc")
    files = {"fixture": [3, hashlib.sha256(b"abc").hexdigest()]}
    inputs.verify(tmp_path, files)
    (tmp_path / "fixture").write_bytes(b"bad")
    with pytest.raises(ValueError):
        inputs.verify(tmp_path, files)
