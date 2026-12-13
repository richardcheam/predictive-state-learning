FROM python:3.11-slim-bookworm@sha256:0f6686ddd2ccdb042d2b5b15f1cc6f015b2fdf5dc159fcccd9d4ad9d70904898
COPY debian.sources /etc/apt/sources.list.d/debian.sources
RUN apt-get update \
    && apt-get install -y --no-install-recommends git ca-certificates libegl1 libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
# Build the wheel with the pinned base's packaging tools before applying the runtime lock.
RUN git clone https://github.com/iitimii/SmolWAM /opt/smolwam \
    && git -C /opt/smolwam checkout --detach dde1e5bfe35c439499343c6d70e9cd32c96d0b36 \
    && python -m pip wheel --no-cache-dir --no-deps --no-build-isolation --wheel-dir /tmp/smolwam-wheel /opt/smolwam
COPY requirements.lock libero.lock ./
RUN python -m pip install --no-cache-dir --require-hashes -r requirements.lock \
    && python -m pip install --no-cache-dir --require-hashes --no-deps --no-build-isolation -r libero.lock \
    && python -m pip install --no-cache-dir --no-deps /tmp/smolwam-wheel/smolwam-1.0.0-py3-none-any.whl
COPY driver.py preflight.py check_dependencies.py ./
ENV MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONHASHSEED=195 HF_HUB_OFFLINE=1 NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics
