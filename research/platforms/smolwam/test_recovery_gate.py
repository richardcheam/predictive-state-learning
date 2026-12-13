"""Check the headless release gate without cloud resources."""

import io
import json
from pathlib import Path
import tempfile
import time
import unittest
from urllib.error import HTTPError
from unittest.mock import patch

from driver import write_json
from recovery_gate import challenge, publish_release, release_record, wait_for_release, read_gcs_release
from session import execute, stage


class RecoveryGateTests(unittest.TestCase):
    def test_cloud_release_reads_selected_generation(self):
        responses = [io.BytesIO(b'{"generation":"42"}'), io.BytesIO(b'{"nonce":"new"}')]
        with patch("recovery_gate.urllib.request.urlopen", side_effect=responses) as get:
            result = read_gcs_release("gs://bucket/inputs/gates/demo.json", "fake", 5)
        self.assertEqual(result, {"nonce": "new"})
        self.assertTrue(get.call_args.args[0].full_url.endswith("?alt=media&generation=42"))

    def test_poll_exact_object_until_release_or_failure(self):
        expected = {"run_id": "expected", "expires": 10}
        metadata = b'{"generation":"42"}'
        valid = json.dumps(expected).encode()

        def missing():
            return HTTPError("https://storage.googleapis.com", 404, "missing", {}, None)

        scenarios = (
            ("missing then valid", [missing(), io.BytesIO(metadata), io.BytesIO(valid)], None),
            ("missing", [missing(), missing()], TimeoutError),
            ("malformed", [io.BytesIO(metadata), io.BytesIO(b"{")], json.JSONDecodeError),
            ("expired", [io.BytesIO(metadata), io.BytesIO(valid)], TimeoutError),
        )
        for name, responses, error in scenarios:
            with self.subTest(name=name):
                ticks = [1]
                def open_response(*args, **kwargs):
                    response = responses.pop(0)
                    if isinstance(response, HTTPError):
                        raise response
                    if name == "expired" and not responses:
                        ticks[0] = 10
                    return response

                def poll():
                    wait_for_release(
                        lambda timeout: read_gcs_release("gs://bucket/inputs/gates/demo.json", "fake", timeout),
                        expected, 10, now=lambda: ticks[0],
                        sleep=lambda delay: ticks.__setitem__(0, ticks[0] + delay),
                    )

                with patch("recovery_gate.urllib.request.urlopen", side_effect=open_response):
                    if error is None:
                        poll()
                    else:
                        with self.assertRaises(error):
                            poll()
                self.assertEqual(responses, [])

    def test_wait_for_matching_release(self):
        ticks = [1]
        records = iter([None, {"run_id": "expected"}])
        wait_for_release(lambda _: next(records), {"run_id": "expected"}, 10,
                         now=lambda: ticks[0], sleep=lambda delay: ticks.__setitem__(0, ticks[0] + delay))

    def test_stale_nonce_and_generation_fail_closed(self):
        expected = {"nonce": "new", "preflight_generation": "42"}
        for release in ({"nonce": "old", "preflight_generation": "42"},
                        {"nonce": "new", "preflight_generation": "41"}):
            with self.subTest(release=release), self.assertRaises(ValueError):
                wait_for_release(lambda _: release, expected, 10, now=lambda: 1)

    def test_late_and_missing_release_time_out(self):
        ticks = [1]
        def sleep(delay):
            ticks[0] += delay

        with self.assertRaises(TimeoutError):
            wait_for_release(lambda _: None, {}, 10, now=lambda: ticks[0], sleep=sleep)

        def late(_):
            ticks[0] = 10
            return {}
        ticks[0] = 1
        with self.assertRaises(TimeoutError):
            wait_for_release(late, {}, 10, now=lambda: ticks[0])

    def test_independent_restore_requires_exact_bytes_before_release(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            preflight = path / "preflight"
            durable = path / "durable"
            scratch = path / "scratch"
            for directory in (preflight, durable, scratch):
                directory.mkdir()
            check = challenge(preflight / "challenge.json", "run-abc", time.time() + 120)
            for name in ("primary_image.png", "wrist_image.png", "sample_forecast.png"):
                (preflight / name).write_bytes(b"\x89PNG\r\n\x1a\n")
            receipt = stage(preflight, str(durable), scratch, "preflight", time.time() + 120)
            target = "gs://bucket/runs/run-abc"
            receipt.update(artifact=target + "/preflight.tar.gz", generation="52")
            published = []

            def cloud(args, timeout):
                if args[2] == "cat":
                    return json.dumps(receipt).encode()
                if args[3] == "--if-generation-match=0":
                    published.append(json.loads(Path(args[4]).read_text()))
                    return b""
                self.assertEqual(args[3], target + "/preflight.tar.gz#52")
                Path(args[4]).write_bytes((durable / "preflight.tar.gz").read_bytes())
                return b""

            with patch("recovery_gate.subprocess.check_output", side_effect=cloud):
                publish_release(target, "run-abc")
                self.assertEqual(published, [release_record(check, receipt)])
                receipt["sha256"] = "0" * 64
                with self.assertRaises(ValueError):
                    publish_release(target, "run-abc")
                self.assertEqual(len(published), 1)

    def test_preflight_or_release_failure_never_starts_episodes(self):
        def run_case(*args):
            self.fail("An episode started before a successful gate")

        def failed_gate(location, receipt):
            self.assertTrue((location / "probe.json").is_file())
            self.assertEqual(receipt["generation"], "123")
            raise TimeoutError("no release")

        def preflight(location, timeout):
            write_json(location / "probe.json", {"ok": True})

        def failed_preflight(location, timeout):
            raise RuntimeError("no EGL")

        for precheck, error in ((preflight, TimeoutError), (failed_preflight, RuntimeError)):
            with self.subTest(precheck=precheck), tempfile.TemporaryDirectory() as temp:
                out = Path(temp) / "run"
                stages = []
                def preserve(location, target, scratch, name, deadline):
                    stages.append(name)
                    return {"generation": "123"}

                with self.assertRaises(error):
                    execute("mock", out, "unused", time.time() + 3000, run_case, preserve,
                            preflight=precheck, release_gate=failed_gate)
                cases = json.loads((out / "metadata" / "cases.json").read_text())
                self.assertEqual(stages, ["planned", "preflight", "final"])
                self.assertEqual(len(cases), 12)
                self.assertTrue(all(case["status"] == "unattempted" for case in cases))


if __name__ == "__main__":
    unittest.main()
