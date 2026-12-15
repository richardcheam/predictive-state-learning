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
