from datetime import datetime, timezone
import json
from pathlib import Path

import pytest

from archive import (
    checksum_cmd,
    freeze,
    inventory_audit,
    restore_check,
    sha256_file,
    upload_cmd,
    verify_cmd,
)
from batch_fixture import FIXTURE, job, output, run_fixture, sha
from batch_g4 import g4_preflight_job, gpu_preflight_job
from check_readiness import evaluate_readiness
from ledger import append_event, read_events, validate_event
from plan import HERE, artifact, create, estimate_cost, template


def test_profiles_and_retention():
    now = datetime(2026, 12, 16, tzinfo=timezone.utc)
    for profile in ("taco-g4", "smolwam-l4"):
        args = create(profile, "us-central1-b", "psl-dev-test", 45, now)
        assert any("no-address" in arg for arg in args)
        assert "--termination-time=2026-12-16T00:44:00Z" in args
        assert "--instance-termination-action=DELETE" in args
        assert "--boot-disk-auto-delete" in args
        assert "--no-restart-on-failure" in args
    entry = artifact("taco", now)
    assert entry["input"].endswith("#1797421845041317")
    assert entry["bundle"].endswith("#1797429822679277")
    assert len(entry["bundle_sha256"]) == 64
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


def test_instance_template_rendering():
    args = template("taco-g4", "psl-tmpl-taco-g4-v1")
    assert args[:4] == ["gcloud", "compute", "instance-templates", "create"]
    assert "psl-tmpl-taco-g4-v1" in args
    assert any("no-address" in arg for arg in args)
    assert "--boot-disk-type=hyperdisk-balanced" in args
    assert "--boot-disk-size=200GB" in args
    assert "--boot-disk-provisioned-iops=3000" in args
    assert "--boot-disk-provisioned-throughput=140" in args
    assert "--boot-disk-auto-delete" in args
    assert "--no-restart-on-failure" in args
    assert "--service-account=psl-worker@predictive-state-learning.iam.gserviceaccount.com" in args
    assert any("enable-oslogin=TRUE" in arg for arg in args)
    with pytest.raises(ValueError, match="template"):
        template("taco-g4", "bad-name")


def test_g4_batch_preflight_spec():
    now = datetime(2026, 12, 16, tzinfo=timezone.utc)
    spec = g4_preflight_job("psl-batch-g4-qual-01", now=now)
    task = spec["taskGroups"][0]["taskSpec"]
    runnables = task["runnables"]
    assert len(runnables) == 3
    stage_r, preflight_r, publish_r = runnables
    assert task["maxRetryCount"] == 0
    assert task["maxRunDuration"] == "900s"
    assert len(spec["labels"]["psl-config-sha256-0"]) == 32
    assert len(spec["labels"]["psl-config-sha256-1"]) == 32

    stage_code = stage_r["container"]["commands"][-1]
    compile(stage_code, "<taco-stage>", "exec")
    assert "#1797429822679277" in stage_code
    assert "#1797421845041317" in stage_code
    assert "bundle_arc.unlink()" in stage_code
    assert "input_arc.unlink()" in stage_code
    assert (
        stage_r["environment"]["variables"]["SSL_CERT_FILE"]
        == "/etc/ssl/certs/ca-certificates.crt"
    )

    env = preflight_r["environment"]["variables"]
    assert env["SSL_CERT_FILE"] == "/etc/ssl/certs/ca-certificates.crt"
    assert env["TACO_NONSTEPPING"] == "1"
    assert env["PSL_QUALIFICATION_ONLY"] == "1"
    assert env["PSL_INPUT_URI"].endswith("#1797421845041317")
    assert env["PSL_BUNDLE_URI"].endswith("#1797429822679277")
    assert "@sha256:" in preflight_r["container"]["imageUri"]
    assert preflight_r["container"]["commands"] == ["/code/guest.sh", "preflight"]
    assert "--network=none" in preflight_r["container"]["options"]
    assert "--runtime=nvidia" not in preflight_r["container"]["options"]
    assert spec["allocationPolicy"]["instances"][0]["installGpuDrivers"] is True
    assert "/var/lib/nvidia/bin:/opt/nvidia-bin:ro" in preflight_r["container"]["volumes"]
    assert "/var/lib/nvidia/lib64:/opt/driver:ro" in preflight_r["container"]["volumes"]
    assert any(v.endswith(":/code:ro") for v in preflight_r["container"]["volumes"])
    assert any(v.endswith(":/inputs:ro") for v in preflight_r["container"]["volumes"])
    assert any(v.endswith(":/out") for v in preflight_r["container"]["volumes"])

    assert publish_r["alwaysRun"] is True
    publish_code = publish_r["container"]["commands"][-1]
    compile(publish_code, "<taco-publish>", "exec")
    assert "/runs/psl-batch-g4-qual-01" in publish_code

    assert spec["allocationPolicy"]["network"]["networkInterfaces"][0][
        "noExternalIpAddress"
    ]
    assert spec["allocationPolicy"]["instances"][0]["policy"]["machineType"] == "g4-standard-48"

    tmpl_spec = g4_preflight_job(
        "psl-batch-g4-qual-02", template_name="psl-tmpl-taco-g4-v1", now=now
    )
    assert tmpl_spec["allocationPolicy"]["instances"] == [
        {
            "instanceTemplate": "projects/predictive-state-learning/global/instanceTemplates/psl-tmpl-taco-g4-v1"
        }
    ]
    with pytest.raises(ValueError, match="expired"):
        g4_preflight_job(
            "psl-batch-g4-qual-01", now=datetime(2027, 1, 1, tzinfo=timezone.utc)
        )
    with pytest.raises(ValueError):
        g4_preflight_job("bad-run-id", now=now)
    with pytest.raises(ValueError):
        g4_preflight_job("psl-batch-g4-qual-01", duration_seconds=60, now=now)

    l4_spec = gpu_preflight_job(
        "smolwam-l4",
        "psl-batch-l4-qual-01",
        region="europe-west1",
        zones=["europe-west1-b"],
        now=now,
    )
    assert l4_spec["allocationPolicy"]["instances"][0]["policy"]["machineType"] == "g2-standard-4"
    assert l4_spec["allocationPolicy"]["location"]["allowedLocations"] == [
        "zones/europe-west1-b"
    ]
    with pytest.raises(ValueError, match="does not belong to region"):
        gpu_preflight_job(
            "smolwam-l4",
            "psl-batch-l4-qual-01",
            region="europe-west1",
            zones=["us-central1-b"],
            now=now,
        )


def test_archive_manifest_and_restore_check(tmp_path):
    src = tmp_path / "src"
    sub = src / "nested"
    sub.mkdir(parents=True)
    (src / "a.txt").write_bytes(b"hello archive\n")
    (sub / "b.bin").write_bytes(b"0123456789")
    (src / ".DS_Store").write_bytes(b"junk")
    (sub / "._b.bin").write_bytes(b"appledouble")

    out = tmp_path / "manifests"
    summary = freeze("sample", src, out)
    assert summary["file_count"] == 2
    assert summary["total_bytes"] == 24
    lines = (out / "sample.sha256").read_text().splitlines()
    assert len(lines) == 2
    assert all(".DS_Store" not in line and "._" not in line for line in lines)

    up = upload_cmd(src, "lacie/sample", dry_run=True)
    assert (
        "--immutable" in up
        and "--checksum" in up
        and "--drive-skip-gdocs" in up
        and "--dry-run" in up
    )
    assert "psl-gdrive:predictive-state-learning/lacie/sample" in up
    chk = verify_cmd(src, "lacie/sample")
    assert chk[:2] == ["rclone", "check"] and "--checksum" in chk
    csum = checksum_cmd(out / "sample.sha256", "lacie/sample")
    assert csum[:3] == ["rclone", "checksum", "sha256"]
    with pytest.raises(ValueError):
        upload_cmd(src, "../escape")
    with pytest.raises(ValueError):
        upload_cmd(src, "/abs")

    _, expected_a = sha256_file(src / "a.txt")
    _, expected_b = sha256_file(sub / "b.bin")
    inv_out = out / "sample.drive_inventory.json"
    audit_res = inventory_audit(
        out / "sample.manifest.json",
        "lacie/sample",
        inv_out,
        lister=lambda _uri: [
            {"Path": "a.txt", "ID": "id1", "Size": 14, "Hashes": {"sha256": expected_a}},
            {"Path": "nested/b.bin", "ID": "id2", "Size": 10, "Hashes": {"sha256": expected_b}},
        ],
    )
    assert audit_res["file_count"] == 2 and audit_res["verified_sha256"] is True
    assert json.loads(inv_out.read_text())["files"][0]["id"] == "id1"

    with pytest.raises(ValueError, match="missing_remote_sha256"):
        inventory_audit(
            out / "sample.manifest.json",
            "lacie/sample",
            lister=lambda _uri: [
                {"Path": "a.txt", "ID": "id1", "Size": 14, "Hashes": {}},
                {"Path": "nested/b.bin", "ID": "id2", "Size": 10, "Hashes": {"sha256": expected_b}},
            ],
        )
    with pytest.raises(ValueError, match="duplicate_paths"):
        inventory_audit(
            out / "sample.manifest.json",
            "lacie/sample",
            lister=lambda _uri: [
                {"Path": "a.txt", "ID": "id1", "Size": 14, "Hashes": {"sha256": expected_a}},
                {"Path": "a.txt", "ID": "id2", "Size": 14, "Hashes": {"sha256": expected_a}},
                {"Path": "nested/b.bin", "ID": "id3", "Size": 10, "Hashes": {"sha256": expected_b}},
            ],
        )

    verified = restore_check(
        [{"remote_subpath": "lacie/sample/a.txt", "expected_sha256": expected_a}],
        fetcher=lambda _uri, dest: dest.write_bytes(b"hello archive\n"),
    )
    assert verified[0]["verified"] is True
    with pytest.raises(ValueError, match="mismatch"):
        restore_check(
            [{"remote_subpath": "lacie/sample/a.txt", "expected_sha256": expected_a}],
            fetcher=lambda _uri, dest: dest.write_bytes(b"corrupted"),
        )


def test_attempt_ledger_validation(tmp_path):
    base_event = {
        "utc": "2026-12-16T15:35:52Z",
        "run_id": "psl-batch-probe-1216c",
        "attempt_id": "attempt-02",
        "parent_attempt": "attempt-01",
        "protocol_sha256": "a" * 64,
        "input_sha256": "b" * 64,
        "route": "us-central1/batch/e2-standard-2",
        "quoted_max_usd": 0.10,
        "cumulative_usd": 0.015,
        "deadline_utc": "2026-12-16T15:50:52Z",
        "config_sha256": "c" * 64,
        "operation_id": "projects/predictive-state-learning/locations/us-central1/jobs/psl-batch-probe-1216c",
        "disposition": "SUCCEEDED",
        "evidence_uri": "gs://predictive-state-learning-p1-artifacts/runs/psl-batch-probe-1216c/receipt.json#1797435429620225",
        "cleanup_verified": True,
        "skipped_options": [],
    }
    ledger_path = tmp_path / "attempts.jsonl"
    append_event(ledger_path, base_event)
    assert read_events(ledger_path) == [base_event]

    missing = dict(base_event)
    missing.pop("cleanup_verified")
    with pytest.raises(ValueError, match="Missing"):
        validate_event(missing)

    bad_key = {**base_event, "extra": {"client_secret": "nope"}}
    with pytest.raises(ValueError, match="Forbidden credential key"):
        validate_event(bad_key)

    bad_val = {**base_event, "route": "GOCSPX-fakevalue12345"}
    with pytest.raises(ValueError, match="Forbidden credential/token value"):
        validate_event(bad_val)


def test_workflows_supervisor_template():
    wf_path = HERE / "workflows_batch_supervisor.yaml"
    text = wf_path.read_text(encoding="utf-8")
    for required in (
        "https://batch.googleapis.com/v1/",
        "jobId: ${job_id}",
        "googleapis.batch.v1.projects.locations.jobs.get",
        "googleapis.batch.v1.projects.locations.jobs.delete",
        "https://batch.googleapis.com/v1/",
        ":cancel",
        "call: http.post",
        "type: OAuth2",
        "googleapis.storage.v1.objects.get",
        "text.url_encode(receipt_object)",
        "max_queue_seconds",
        "cancel_reason",
        "delete_warning",
        "delete_on_terminal",
        "teardown_reserve_seconds",
        "teardown_confirmed",
        "verify_duplicate_config",
        "reconciled_duplicate",
        "validate_workload_policy",
        "next: poll_status",
        "Refusing duplicate job_id with mismatched config_sha256",
        "240",
        'default(map.get(task_spec, "maxRetryCount"), -1) != 0',
    ):
        assert required in text

    try:
        import yaml  # type: ignore

        doc = yaml.safe_load(text)
        assert "main" in doc and "steps" in doc["main"]
        for step_map in doc["main"]["steps"]:
            for step_body in step_map.values():
                if isinstance(step_body, dict) and "switch" in step_body:
                    for case in step_body["switch"]:
                        assert "assign" not in case
    except ImportError:
        pass
    assert "set_queue_deadline_reason:" in text and "set_exec_deadline_reason:" in text


def test_cost_estimator():
    g4 = estimate_cost("taco-g4", 15)
    assert g4["credit_offset"] == 0.0
    assert g4["gross_estimate_usd"] == pytest.approx(0.6206, abs=1e-3)
    l4 = estimate_cost("smolwam-l4", 15, egress_gib=1.0)
    assert l4["egress_usd"] == pytest.approx(0.12, abs=1e-6)
    assert l4["gross_estimate_usd"] > 0.35
    with pytest.raises(ValueError):
        estimate_cost("taco-g4", 0)
    with pytest.raises(ValueError):
        estimate_cost("unknown", 15)


def test_readiness_checker_offline():
    now = datetime(2026, 12, 16, tzinfo=timezone.utc)

    def make_runner(instances_payload="[]", worker_disabled=False):
        def fake_run(argv):
            cmd = " ".join(argv)
            if "compute instances list" in cmd:
                return instances_payload
            if " list " in cmd and "--format=json" in cmd:
                return "[]"
            if "subnets describe" in cmd:
                return json.dumps({"privateIpGoogleAccess": True})
            if "service-accounts describe" in cmd:
                payload = {
                    "email": "psl-worker@predictive-state-learning.iam.gserviceaccount.com"
                }
                if worker_disabled:
                    payload["disabled"] = True
                return json.dumps(payload)
            if "services list" in cmd:
                return "\n".join(
                    [
                        "batch.googleapis.com",
                        "compute.googleapis.com",
                        "storage.googleapis.com",
                        "artifactregistry.googleapis.com",
                        "logging.googleapis.com",
                        "drive.googleapis.com",
                        "workflows.googleapis.com",
                    ]
                )
            if argv[:2] == ["rclone", "about"]:
                return json.dumps({"total": 5497558138880, "free": 5400000000000})
            if argv[:2] == ["rclone", "lsd"]:
                return "           0 2026-12-16 22:19:14        -1 predictive-state-learning\n"
            raise AssertionError(f"Unexpected command: {argv}")

        return fake_run

    ok = evaluate_readiness(
        run=make_runner("[]"), now=now, skip_remote_artifact=True
    )
    assert ok["passed"] is True
    assert ok["clean_inventories"] is True
    assert ok["worker_enabled"] is True
    assert ok["drive_isolated"] is True

    disabled = evaluate_readiness(
        run=make_runner("[]", worker_disabled=True), now=now, skip_remote_artifact=True
    )
    assert disabled["passed"] is False
    assert disabled["worker_enabled"] is False

    dirty = evaluate_readiness(
        run=make_runner('[{"name":"stray-vm"}]'), now=now, skip_remote_artifact=True
    )
    assert dirty["passed"] is False
    assert dirty["clean_inventories"] is False
    assert dirty["inventories"]["instances"] == 1
