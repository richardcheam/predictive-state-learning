from datetime import datetime, timezone
import json

import pytest

from batch_fixture import FIXTURE, job, output, run_fixture, sha
from plan import artifact, create


def test_profiles_and_retention():
    now = datetime(2026, 12, 16, tzinfo=timezone.utc)
    for profile in ("taco-g4", "smolwam-l4"):
        args = create(profile, "us-central1-b", "psl-dev-test", 45, now)
        assert any("no-address" in arg for arg in args)
        assert "--termination-time=2026-12-16T00:44:00Z" in args
        assert "--instance-termination-action=DELETE" in args
        assert "--boot-disk-auto-delete" in args
        assert "--no-restart-on-failure" in args
    assert artifact("taco", now)["input"].endswith("#1797421845041317")
    with pytest.raises(ValueError, match="expired"):
        artifact("taco", datetime(2027, 1, 1, tzinfo=timezone.utc))
    with pytest.raises(ValueError):
        create("taco-g4", "us-central1-b", "psl-dev-test", 120, now)


def test_native_batch_job():
    spec = job("psl-batch-probe-test", "123")
    task = spec["taskGroups"][0]["taskSpec"]
    assert task["maxRetryCount"] == 0
    assert task["maxRunDuration"] == "300s"
    assert (
        task["runnables"][0]["environment"]["variables"]["SSL_CERT_FILE"]
        == "/etc/ssl/certs/ca-certificates.crt"
    )
    assert spec["allocationPolicy"]["network"]["networkInterfaces"][0][
        "noExternalIpAddress"
    ]
    code = task["runnables"][0]["container"]["commands"][-1]
    compile(code, "<batch>", "exec")
    assert "/fixture.txt#123" in code
    with pytest.raises(ValueError):
        job("psl-batch-probe-test", "latest")


@pytest.mark.parametrize("data", [FIXTURE, b"wrong"])
def test_fixture_receipt(tmp_path, data):
    objects = {"input#1": data}

    def transfer(method, uri, path):
        if method == "get":
            path.write_bytes(objects[uri])
        else:
            assert uri not in objects
            objects[uri] = path.read_bytes()
            return "2"

    if data != FIXTURE:
        with pytest.raises(ValueError):
            run_fixture(transfer, "input#1", "runs/test", tmp_path)
        assert len(objects) == 1
        return
    run_fixture(transfer, "input#1", "runs/test", tmp_path)
    raw = objects["runs/test/result.json"]
    assert json.loads(raw) == output(FIXTURE)
    assert json.loads(objects["runs/test/receipt.json"]) == {
        "generation": "2",
        "sha256": sha(raw),
    }


def test_cancellation_fixture_is_bounded():
    task = job("psl-batch-probe-cancel", "1", cancel=True)["taskGroups"][0]["taskSpec"]
    assert (
        task["runnables"][0]["environment"]["variables"]["SSL_CERT_FILE"]
        == "/etc/ssl/certs/ca-certificates.crt"
    )
    code = task["runnables"][0]["container"]["commands"][-1]
    compile(code, "<batch-cancel>", "exec")
    assert "/started.json" in code and "time.sleep(210)" in code
    assert "run_fixture(" not in code
    assert task["maxRetryCount"] == 0 and task["maxRunDuration"] == "300s"
