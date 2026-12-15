"""Non-scientific fixtures. No simulator, checkpoints or cloud credentials required."""

import subprocess
import time
from pathlib import Path
import importlib.util
import pytest


def module(name):
    spec = importlib.util.spec_from_file_location(
        name, Path(__file__).with_name(name + ".py")
    )
    obj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


def test_private_launch(tmp_path):
    generate = module("make_startup").generate
    with pytest.raises(ValueError):
        generate("contactworld:latest")
    s = generate(
        "us-central1-docker.pkg.dev/predictive-state-learning/psl-smolwam/contactworld@sha256:"
        + "b" * 64
    )
    path = tmp_path / "entry.sh"
    path.write_text(s)
    subprocess.run(["bash", "-n", str(path)], check=True)
    ref = "gs://predictive-state-learning-p1-artifacts/inputs/test.tar.gz#123"
    for seconds, mode, ok in [
        (7139, "gpu", True),
        (7200, "gpu", False),
        (5000, "gpu", False),
        (7139, "p2", False),
    ]:
        cmd = [
            "bash",
            str(path),
            "--validate-launch",
            "psl-cw-peg-01",
            str(int(time.time() + seconds)),
            ref,
            "1" * 64,
            ref,
            "2" * 64,
            mode,
        ]
        assert (subprocess.run(cmd).returncode == 0) == ok


def test_capture():
    torch = pytest.importorskip("torch")
    import numpy as np
    from types import SimpleNamespace

    query = module("capture").query

    class Fake:
        def criterion(self, pred_rollout, goal_emb):
            return ((pred_rollout[:, :, -1] - goal_emb[:, None]) ** 2).sum(-1)

        def get_cost(self, action_candidates):
            return self.criterion(
                pred_rollout=action_candidates, goal_emb=torch.zeros(4, 6)
            )

    class Planner:
        cfg = SimpleNamespace(
            vision_key="pc",
            use_tactile=False,
            action_magnitude_weight=0.01,
            action_smooth_weight=0.05,
        )
        model = Fake()

        def plan(self, current, goal, previous):
            for _ in range(4):
                x = torch.randn(4, 100, 6, 6).clamp(-1, 1)
                cost = (
                    self.model.get_cost(action_candidates=x)
                    + 0.01 * x.square().mean((-1, -2))
                    + 0.05 * x.diff(dim=2).square().mean((-1, -2))
                )
                idx = torch.topk(cost, 8, largest=False).indices[:, 0]
            seq = x[torch.arange(4), idx].numpy()
            return seq[:, 0], seq, cost[torch.arange(4), idx].numpy()

    p = Planner()
    args = ({"pc": None}, {"pc": None}, None)
    torch.manual_seed(42)
    expected = p.plan(*args)
    after = torch.get_rng_state()
    torch.manual_seed(42)
    action, trace = query(p, *args)
    np.testing.assert_array_equal(action, expected[0])
    assert torch.equal(after, torch.get_rng_state())
    assert trace["noise"].shape == (4, 4, 100, 6, 6)
    with pytest.raises(ValueError):
        query(p, {"pc": None, "plug_pos": None}, args[1], None)
