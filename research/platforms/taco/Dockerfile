FROM ubuntu:22.04
SHELL ["/bin/bash","-euo","pipefail","-c"]
ENV DEBIAN_FRONTEND=noninteractive PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_CACHE_DIR=1 PIP_DEFAULT_TIMEOUT=180 UV_HTTP_TIMEOUT=180 UV_NATIVE_TLS=true GIT_LFS_SKIP_SMUDGE=1 NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics ACCEPT_EULA=Y OMNI_KIT_ACCEPT_EULA=YES
RUN apt-get update && apt-get install -y --no-install-recommends git git-lfs curl ca-certificates build-essential pkg-config libgl1 libglx0 libegl1 libglib2.0-0 libsm6 libxext6 libxrender1 libxrandr2 libxi6 libxinerama1 libxcursor1 libxfixes3 ffmpeg libvulkan1 vulkan-tools libgomp1 libusb-1.0-0 libxt6 libxkbcommon0 libxkbcommon-x11-0 libxcb-xinerama0 libxcb-cursor0 libnss3 libasound2 libxcomposite1 libxdamage1 libxtst6 libglu1-mesa libfontconfig1 libdbus-1-3 libnuma1 libgstreamer1.0-0 unzip && dpkg-query -W >/opt/packages.tsv && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.9.18 /uv /usr/local/bin/uv
ENV UV_PYTHON_INSTALL_DIR=/opt/python UV_LINK_MODE=copy UV_PYTHON=3.11
WORKDIR /opt
RUN uv python install 3.11 && uv venv --seed /opt/sim && /opt/sim/bin/python -V
RUN for item in NathanWu7/T2-VLA:53495aded6bf2c476a02ad39847234252c2faa1e xiangixn/Taco:e721ee7d6ae5be4f5316a22c7935393547032379 isaac-sim/IsaacLab:3c6e67bb5c7ada942a6d1884ab69338f57596f77; do repo=${item%:*}; sha=${item#*:}; folder=${repo#*/}; git init -q "$folder"; git -C "$folder" fetch --depth 1 "https://github.com/$repo.git" "$sha"; git -C "$folder" checkout -q --detach FETCH_HEAD; test "$(git -C "$folder" rev-parse HEAD)" = "$sha"; done
RUN cd T2-VLA && git submodule update --init --recursive --depth 1 && uv sync --frozen --group dev && uv pip freeze >/opt/t2.lock && uv cache clean
ENV PATH=/opt/sim/bin:${PATH}
RUN python -m pip install pip==25.3 setuptools==80.9.0 wheel==0.45.1 toml && python -m pip install torch==2.7.0+cu128 torchvision==0.22.0+cu128 --extra-index-url https://download.pytorch.org/whl/cu128
RUN python -m pip install 'isaacsim[all,extscache]==5.1.0' --extra-index-url https://pypi.nvidia.com
WORKDIR /opt/Taco
RUN python -m pip install --no-build-isolation flatdict==4.0.1 && LAB=/opt/IsaacLab/source && python -m pip install 'isaacsim[all,extscache]==5.1.0' -e "$LAB/isaaclab" -e "$LAB/isaaclab_assets" -e "$LAB/isaaclab_tasks" -e "$LAB/isaaclab_rl" -e "$LAB/isaaclab_mimic" -e source/tac_manip huggingface_hub==1.16.1 typer==0.22.0 && python -m pip install -e 'benchmarks/openpi/openpi-client[sim]' tyro==0.9.17 typeguard==4.4.2 typing-extensions==4.12.2 && python -m pip check && python -m pip freeze >/opt/sim.lock
RUN python -c "import cv2, torch, tyro, torch_scatter, isaacsim; assert torch.__version__=='2.7.0+cu128'" && cd /opt/T2-VLA && .venv/bin/python -c "from openpi.training.config import get_config; assert get_config('pi05_lora_tacfield_pick_and_place_sim_replay_4x4').model.effective_action_dim==13"
