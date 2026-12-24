import os, sys, time, subprocess, json
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "smolwam"))
import worker, restore, bootstrap, recovery_gate


def test_bounds(tmp_path):
    image = (
        "us-central1-docker.pkg.dev/predictive-state-learning/psl-smolwam/taco@sha256:"
        + "a" * 64
    )
    text = bootstrap.generate(image)
    path = tmp_path / "startup"
    path.write_text(text)
    subprocess.run(["bash", "-n", str(path)], check=True)
    subprocess.run(
        ["bash", "-n", str(Path(__file__).with_name("guest.sh"))], check=True
    )
    for span, ok in [(5340, True), (2940, False), (5500, False)]:
        result = subprocess.run(
            [
                "bash",
                str(path),
                "--validate-launch",
                restore.RUN,
                str(int(time.time()) + span),
            ]
            + [restore.BASE + "/inputs/a#1", "a" * 64] * 2
            + ["gpu"]
        )
        assert (result.returncode == 0) == ok


@pytest.mark.parametrize("bad", [False, True])
def test_gate(tmp_path, monkeypatch, bad):
    monkeypatch.setattr(restore, "validate", lambda _: None)
    store = tmp_path / "store"
    store.mkdir()
    for k, v in dict(
        WORK=str(tmp_path),
        RUN=restore.RUN,
        IMAGE="fixture",
        BUCKET=restore.BASE,
        DEADLINE=str(int(time.time()) + 5340),
    ).items():
        monkeypatch.setenv("P1_" + k, v)
    calls = []

    def execute(command, name, path, *args):
        assert "--network=none" in command
        calls.append(command[-1])
        (path / "device.csv").write_text("RTX PRO 6000")
        (path / "compatibility.log").write_text("System checking result: PASSED")
        (path / "vulkan.txt").write_text("VK_KHR_ray_tracing_pipeline")

    monkeypatch.setattr(worker, "execute", execute)

    def stage(path, target, root, label, deadline, max_bytes):
        import tarfile, hashlib

        p = store / (label + ".tar.gz")
        with tarfile.open(p, "w:gz") as f:
            f.add(path, arcname=".")
        assert p.stat().st_size <= max_bytes
        rec = dict(
            generation="123",
            bytes=p.stat().st_size,
            artifact=target + "/" + p.name,
            sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
        )
        (store / (label + ".receipt.json")).write_text(json.dumps(rec))
        return rec

    monkeypatch.setattr(worker, "stage", stage)

    def read(gate, *_):
        arm = gate.split("-")[-1].split(".")[0]
        dest = tmp_path / "operator"
        dest.mkdir(exist_ok=True)
        import shutil

        shutil.copy(store / (arm + ".tar.gz"), dest)
        rec = restore.restore(dest, arm)
        restore.release(dest, arm, rec, None)
        answer = json.loads((dest / (arm + ".release.json")).read_text())
        if bad:
            answer["nonce"] = "stale"
        return answer

    monkeypatch.setattr(worker, "read_gcs_release", read)
    monkeypatch.setattr(restore, "audit", lambda *_: True)
    monkeypatch.setattr(
        subprocess,
        "check_output",
        lambda cmd, **kw: (
            "fixture" if cmd[1] == "auth" else (store / Path(cmd[-1]).name).read_bytes()
        ),
    )
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kw: None)
    if bad:
        with pytest.raises(ValueError):
            worker.main()
        assert calls == ["preflight"]
    else:
        worker.main()
        assert calls == ["preflight", "0", "1"]
    assert (store / "final.receipt.json").is_file()


@pytest.mark.parametrize(
    "report",
    [
        "",
        "System checking result: FAILED",
        "System checking result: PASSED\nSystem checking result: FAILED",
    ],
)
def test_checker_rejects_bad_report(tmp_path, report):
    from taco_preflight import checker

    path = tmp_path / "checker.log"
    path.write_text(report)
    with pytest.raises(ValueError):
        checker(path)


def test_nonstepping_hook():
    import recorder

    if "TACO_CLIENT" not in os.environ:
        pytest.skip("requires private pinned source")
    source = Path(os.environ["TACO_CLIENT"]).read_bytes()
    text = recorder.patch(source, nonstepping=True)
    assert text.index("trace.response(0, started") < text.index(
        "env.step(", text.index("trace.response(0, started")
    )


@pytest.mark.parametrize(
    "event", ["expired", "recovery failed", "complete", "interrupted"]
)
def test_supervision_teardown(event):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from supervise_gce import supervise

    resources = {"instances": [{"name": "fixture"}], "disks": [{"name": "fixture"}]}

    def command(argv, **kwargs):
        if argv[1:4] == ["compute", "instances", "delete"]:
            resources["instances"].clear()
            resources["disks"].clear()
        elif argv[1:2] == ["compute"]:
            return subprocess.CompletedProcess(argv, 0, json.dumps(resources[argv[2]]))
        elif argv[0] == "recover":
            if event == "interrupted":
                raise KeyboardInterrupt
            if event == "recovery failed":
                raise subprocess.CalledProcessError(1, argv)
        return subprocess.CompletedProcess(argv, 0)

    config = dict(
        gcloud="gcloud",
        project="fixture",
        zone="fixture",
        instance="fixture",
        gates=[
            dict(
                name="test",
                expires=0 if event == "expired" else 10,
                receipt="fixture",
                recover=["recover"],
            )
        ],
    )
    if event == "complete":
        supervise(config, command=command, now=lambda: 1)
    else:
        errors = {
            "expired": TimeoutError,
            "recovery failed": subprocess.CalledProcessError,
            "interrupted": KeyboardInterrupt,
        }
        with pytest.raises(errors[event]):
            supervise(config, command=command, now=lambda: 1)
    assert resources == {"instances": [], "disks": []}


def test_private_cache_is_writable_and_input_keeps_bytes(tmp_path):
    import stat

    staged = tmp_path / "input" / "big_vision" / "paligemma_tokenizer.model"
    staged.parent.mkdir(parents=True)
    staged.write_bytes(b"synthetic-tokenizer")
    staged.chmod(0o444)
    private_cache = tmp_path / "private"
    guest = Path(__file__).with_name("guest.sh").read_text()
    install = guest[
        guest.index('mkdir -p "$OPENPI_DATA_HOME/big_vision"') : guest.index(
            "export XLA_PYTHON"
        )
    ]
    install = install.replace("/inputs/cache", str(tmp_path / "input"))
    subprocess.run(
        ["bash", "-eu", "-c", install],
        check=True,
        env={**os.environ, "OPENPI_DATA_HOME": str(private_cache)},
    )
    mounted = private_cache / "big_vision" / staged.name
    private_cache.chmod(0o777)
    mounted.chmod(0o666)
    assert mounted.read_bytes() == staged.read_bytes()
    assert stat.S_IMODE(staged.stat().st_mode) == 0o444


def test_terminal_receipt_race_recovers_already_published_case():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from supervise_gce import supervise

    probes = []
    actions = []
    live = ["fixture"]

    def command(argv, **kwargs):
        if argv[1:4] == ["compute", "instances", "delete"]:
            live.clear()
        elif argv[1:2] == ["compute"]:
            resources = live if argv[2] == "instances" else []
            return subprocess.CompletedProcess(
                argv, 0, json.dumps([{"name": name} for name in resources])
            )
        elif argv[:1] == ["recover"]:
            actions.append(argv[1])
        elif argv[-1] == "gentle-receipt":
            probes.append(argv[-1])
            return subprocess.CompletedProcess(argv, 1 if len(probes) == 1 else 0)
        return subprocess.CompletedProcess(argv, 0)

    config = dict(
        gcloud="gcloud",
        project="fixture",
        zone="fixture",
        instance="fixture",
        terminal_receipt="final-receipt",
        recover_terminal=["recover", "unexpected"],
        gates=[
            dict(
                name=gate,
                expires=10,
                receipt=gate + "-receipt",
                recover=["recover", gate],
            )
            for gate in ("gentle", "final")
        ],
    )
    supervise(config, command=command, now=lambda: 1)
    assert actions == ["gentle", "final"]
    assert not live
