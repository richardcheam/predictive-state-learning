"""Check graphics evidence selection without provisioning hardware."""

from pathlib import Path
import subprocess
import time
from unittest.mock import patch

from graphics import diagnose


def test_cos_driver_mount_only_after_loader_evidence(tmp_path):
    (tmp_path / "graphics-host.log").write_text("libEGL_nvidia.so.0")
    commands = []

    def container(command, name, log, timeout):
        commands.append(command)
        if len(commands) == 1:
            log.write_text("dlopen failure libEGL_nvidia.so.0: missing")
            raise subprocess.CalledProcessError(1, command)
        log.write_text("NVIDIA L4")

    with patch("session.run_container", side_effect=container), patch("session.stage") as stage:
        args = diagnose("image", "model", "vae", "assets", tmp_path, "target", time.time() + 7140)
    assert len(commands) == 2
    assert "--network" in commands[1] and "none" in commands[1]
    assert "--privileged" not in commands[1]
    assert any("src=/var/lib/nvidia/lib64" in arg for arg in args)
    assert (Path(tmp_path) / "graphics" / "selected.json").is_file()
    assert stage.call_args.args[3] == "graphics"
