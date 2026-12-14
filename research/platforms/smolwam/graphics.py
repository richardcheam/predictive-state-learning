"""Select a verified graphics configuration on the existing COS allocation."""

import json
import os
from pathlib import Path
import subprocess
import time
import uuid



def diagnose(image, model, vae, assets, work, target, deadline, *, reserve=5400, max_bytes=None, device="L4"):
    from session import container_command, run_container, stage, time_budget

    out = work / "graphics"
    out.mkdir()
    host = work / "graphics-host.log"
    (out / host.name).write_bytes(host.read_bytes())
    scratch = work / "graphics-staging"
    scratch.mkdir()
    diagnosis_deadline = min(deadline - reserve, time.time() + 1200)
    def attempt(label, arguments, reason):
        location = out / label
        location.mkdir()
        (location / "configuration.json").write_text(json.dumps({"args": arguments, "reason": reason}))
        name = f"psl-egl-{uuid.uuid4().hex}"
        mount = ("--mount", f"type=bind,src={Path(__file__).with_name('egl_probe.py')},dst=/app/egl_probe.py,readonly")
        command = container_command(image, model, vae, assets, location, name, cos=True,
                                    graphics_args=(*arguments, *mount, "--env", f"PSL_EXPECTED_EGL_DEVICE={device}"))
        log = location / "egl.log"
        try:
            run_container([*command, "python", "-u", "/app/egl_probe.py"], name, log,
                          time_budget(diagnosis_deadline, 240))
        except subprocess.CalledProcessError:
            return False, log.read_text()
        return True, log.read_text()

    def vendor_args(label, library):
        config = out / f"{label}.json"
        config.write_text(json.dumps({"file_format_version": "1.0.0", "ICD": {"library_path": library}}))
        os.chmod(config, 0o444)
        return ("--mount", f"type=bind,src={config},dst=/psl-egl-vendor.json,readonly",
                "--env", "__EGL_VENDOR_LIBRARY_FILENAMES=/psl-egl-vendor.json")

    try:
        arguments = ()
        passed, log = attempt("baseline-cdi", arguments, "Compare actual mounts, device and EGL loader.")
        if not passed and "dlopen OK libEGL_nvidia.so.0" in log and any(error in log for error in (
                "Cannot initialize a EGL device display", "Expected hardware NVIDIA rendering")):
            arguments = vendor_args("explicit-vendor", "libEGL_nvidia.so.0")
            passed, log = attempt("explicit-vendor", arguments, "NVIDIA vendor loads, but default EGL failed.")
        if (not passed and "libEGL_nvidia.so.0" in host.read_text()
                and ("dlopen failure libEGL_nvidia.so.0" in log or "not found" in log)):
            driver = "/usr/local/nvidia/lib64"
            arguments = (*vendor_args("cos-driver-mount", f"{driver}/libEGL_nvidia.so.0"), "--mount",
                         f"type=bind,src=/var/lib/nvidia/lib64,dst={driver},readonly",
                         "--env", f"LD_LIBRARY_PATH={driver}")
            passed, _ = attempt("cos-driver-mount", arguments,
                                "Host NVIDIA EGL library present; CDI container loader failed.")
        if not passed:
            raise RuntimeError(f"No verified hardware EGL configuration for {device}")
        (out / "selected.json").write_text(json.dumps({"graphics_args": arguments}))
        return arguments
    finally:
        stage(out, target, scratch, "graphics", min(deadline - 900, time.time() + 150),
              max_bytes=max_bytes)
