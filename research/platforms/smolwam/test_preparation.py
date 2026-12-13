"""Standard-library mocked checks; no CUDA, weights or simulator required."""

import json
from pathlib import Path
import subprocess
import tempfile
import time
import unittest

from driver import Observer, write_json
from session import CASES, execute, stage, time_budget


class PreparationTests(unittest.TestCase):
    def test_cos_launch_rejects_missing_or_invalid_metadata(self):
        startup = Path(__file__).with_name("cos_startup.sh")
        digest = "a" * 64
        bundle = "gs://predictive-state-learning-p1-artifacts/inputs/test/supervisor.tar.gz#123"
        inputs = "gs://predictive-state-learning-p1-artifacts/inputs/test/inputs.tar.gz#456"
        valid = ["psl-test", "1797160000", bundle, digest, inputs, digest, "gpu"]

        def check(values):
            return subprocess.run(["bash", str(startup), "--validate-launch", *values],
                                  capture_output=True, timeout=5).returncode

        self.assertEqual(check(valid), 0)
        for index, value in ((0, ""), (1, "123"), (2, bundle.split("#")[0]), (3, ""),
                             (4, inputs.replace("#456", "#0")), (5, "invalid"), (6, "probe")):
            with self.subTest(index=index):
                candidate = valid.copy()
                candidate[index] = value
                self.assertNotEqual(check(candidate), 0)

    def test_observer_preserves_actions_and_transitions(self):
        class Policy:
            last_timing = {"total": 0.1}

            def predict_action(self, observation, instruction, return_future=False):
                self.inputs = observation, instruction
                actions = [[0.1], [0.2]]
                return (actions, "forecast") if return_future else actions

        class Environment:
            def step(self, action):
                self.transition = (tuple(action), 0, action == [0.2], {})
                return self.transition

        policy, env = Policy(), Environment()
        observer = Observer(policy, env, 2, {1})
        expected = policy.predict_action("obs", "task")
        self.assertEqual(observer.predict_action("obs", "task"), expected)
        self.assertEqual(policy.inputs, ("obs", "task"))
        for action in expected:
            self.assertIs(observer.step(action), env.transition)
        self.assertEqual(observer.aligned, [(1, 2, "obs", "forecast", (0.2,))])
        self.assertTrue(observer.done)

    def test_fallback_and_policy_failure_are_preserved(self):
        calls = []

        def run_case(model, key, location, timeout, forecast):
            calls.append((key, forecast))
            (location / "rollout.mp4").touch()
            write_json(location / "episode.json", {
                "suite": key[0], "task": key[1], "trial": 0,
                "success": key == CASES[-1], "forecast_status": "aligned" if key == CASES[3] else "endpoint_unavailable"
            })

        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            target = path / "durable"
            target.mkdir()
            execute("mock", path / "run", str(target), time.time() + 1800, run_case, stage)
            self.assertEqual([key for key, forecast in calls if forecast], [CASES[0], CASES[3]])
            self.assertEqual(len(calls), 12)
            self.assertEqual(len(list(target.glob("*.tar.gz"))), 26)
            self.assertEqual(len(list(target.glob("*.receipt.json"))), 26)
            receipts = json.loads((path / "run/metadata/receipts.json").read_text())
            self.assertEqual(len(receipts), 25)
            self.assertTrue(all(receipt["bytes"] > 0 for receipt in receipts))

    def test_expired_deadline_rejects_work(self):
        with self.assertRaises(TimeoutError):
            time_budget(time.time() - 1, 90)

    def test_publication_failure_is_separate_from_policy_failure(self):
        def run_case(model, key, location, timeout, forecast):
            (location / "rollout.mp4").touch()
            write_json(location / "episode.json", {
                "suite": key[0], "task": key[1], "trial": 0, "success": False,
                "forecast_status": "endpoint_unavailable",
            })

        def preserve(location, target, scratch, name, deadline):
            if name == "libero_spatial-0-0":
                raise RuntimeError("mock transfer failure")

        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / "run"
            with self.assertRaisesRegex(RuntimeError, "mock transfer failure"):
                execute("mock", out, "unused", time.time() + 1800, run_case, preserve)
            cases = json.loads((out / "metadata" / "cases.json").read_text())
            self.assertEqual(cases[0]["status"], "completed")
            self.assertEqual(cases[0]["artifact_status"], "publication_failed")
            self.assertEqual(cases[1]["status"], "unattempted")

    def test_timeout_preserves_interrupted_and_unattempted(self):
        def run_case(model, key, location, timeout, forecast):
            raise subprocess.TimeoutExpired("mock", timeout)

        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / "run"
            with self.assertRaises(subprocess.TimeoutExpired):
                execute("mock", out, "unused", time.time() + 1800, run_case, lambda *args: None)
            cases = json.loads((out / "metadata" / "cases.json").read_text())
            self.assertEqual(cases[0]["status"], "interrupted")
            self.assertTrue(all(case["status"] == "unattempted" for case in cases[1:]))


if __name__ == "__main__":
    unittest.main()
