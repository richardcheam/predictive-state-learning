"""Inspect the real GPU container and prove rendering before loading a model."""

import ctypes
import glob
import json
import os
from pathlib import Path
import subprocess


def inspect():
    for key in ("NVIDIA_DRIVER_CAPABILITIES", "NVIDIA_VISIBLE_DEVICES", "LD_LIBRARY_PATH",
                "__EGL_VENDOR_LIBRARY_FILENAMES", "MUJOCO_EGL_DEVICE_ID"):
        print(key, os.environ.get(key))
    print("devices", sorted(glob.glob("/dev/nvidia*") + glob.glob("/dev/dri/*")))
    for line in Path("/proc/self/mountinfo").read_text().splitlines():
        if any(word in line for word in ("nvidia", "glvnd", "/dev/dri")):
            print("mount", line)
    for name in sorted(glob.glob("/usr/share/glvnd/egl_vendor.d/*.json")
                       + glob.glob("/etc/glvnd/egl_vendor.d/*.json")
                       + glob.glob("/psl-egl-vendor.json")):
        print("vendor JSON", name, Path(name).read_text())
    for name in ("libEGL.so.1", "libEGL_nvidia.so.0", "libnvidia-glcore.so.580.178.04"):
        try:
            ctypes.CDLL(name)
        except OSError as error:
            print("dlopen failure", name, error)
        else:
            print("dlopen OK", name)
    for line in sorted(set(Path("/proc/self/maps").read_text().splitlines())):
        path = line.split()[-1]
        if path.startswith("/") and any(lib in path for lib in ("libEGL", "libnvidia-glcore")):
            print("loaded library", path)
    for pattern in ("/usr/lib/*/libEGL_nvidia.so.0", "/usr/local/nvidia/lib64/libEGL_nvidia.so.0",
                    "/usr/lib/*/libnvidia-glcore.so.*", "/usr/local/nvidia/lib64/libnvidia-glcore.so.*"):
        for library in sorted(glob.glob(pattern)):
            print("dependencies", library)
            subprocess.run(["ldd", library], check=False, timeout=10)


def render(out):
    import imageio.v2 as imageio
    import mujoco
    from mujoco.egl import egl_ext as egl
    from OpenGL import GL
    from robosuite.renderers.context.egl_context import EGLGLContext
    from smolwam.envs.libero import NUM_STEPS_WAIT, benchmark_suite, dummy_action, make_env, policy_observation
    from driver import validate_observation

    print("EGL client extensions", egl.eglQueryString(egl.EGL_NO_DISPLAY, egl.EGL_EXTENSIONS))
    print("EGL device count", len(egl.eglQueryDevicesEXT()))
    context = EGLGLContext(64, 64, -1)
    try:
        context.make_current()
        vendor = GL.glGetString(GL.GL_VENDOR).decode()
        renderer = GL.glGetString(GL.GL_RENDERER).decode()
        print("OpenGL", vendor, renderer, GL.glGetString(GL.GL_VERSION))
        expected = os.environ.get("PSL_EXPECTED_EGL_DEVICE", "L4")
        if expected not in ("L4", "RTX PRO 6000") or "NVIDIA" not in vendor.upper() or expected not in renderer.upper():
            raise RuntimeError(f"Expected hardware NVIDIA rendering on {expected}, got {vendor} / {renderer}")
    finally:
        context.free()

    if expected == "RTX PRO 6000":
        import torch

        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
            raise RuntimeError("The alternate GPU did not expose native CUDA bf16")
        device_name = torch.cuda.get_device_name(0)
        if expected not in device_name.upper():
            raise RuntimeError(f"Unexpected CUDA device {device_name}")
        sample = torch.full((32, 32), 0.5, dtype=torch.bfloat16, device="cuda")
        result = sample @ sample
        if result.dtype != torch.bfloat16 or not torch.all(result == 8).item():
            raise RuntimeError("Alternate GPU bf16 matmul check failed")
        print("CUDA native bf16", device_name, torch.version.cuda)

    model = mujoco.MjModel.from_xml_string(
        '<mujoco><worldbody><light pos="0 0 2"/><geom type="sphere" size=".2" '
        'rgba=".9 .2 .1 1"/></worldbody></mujoco>'
    )
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    with mujoco.Renderer(model, height=64, width=64) as renderer:
        renderer.update_scene(data)
        pixels = renderer.render()
        if pixels.max() == pixels.min():
            raise RuntimeError("Blank minimal MuJoCo render")
        imageio.imwrite(out / "mujoco.png", pixels)
    suite = benchmark_suite("libero_spatial")
    env, _ = make_env(suite.get_task(0))
    try:
        env.reset()
        obs = env.set_init_state(suite.get_task_init_states(0)[0])
        for _ in range(NUM_STEPS_WAIT):
            obs, _, _, _ = env.step(dummy_action())
        if env.check_success():
            raise RuntimeError("Preflight initial task already successful")
        observation = policy_observation(obs)
        validate_observation(observation)
        for key in ("primary_image", "wrist_image"):
            imageio.imwrite(out / f"{key}.png", observation[key])
    finally:
        env.close()


if __name__ == "__main__":
    inspect()
    render(Path("/out"))
