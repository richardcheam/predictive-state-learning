FROM python:3.11-slim-bookworm@sha256:0f6686ddd2ccdb042d2b5b15f1cc6f015b2fdf5dc159fcccd9d4ad9d70904898
SHELL ["/bin/bash", "-euo", "pipefail", "-c"]
ENV DEBIAN_FRONTEND=noninteractive PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_CACHE_DIR=1 PIP_DEFAULT_TIMEOUT=180

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates build-essential libgl1 libglib2.0-0 libsdl2-2.0-0 \
    && rm -rf /var/lib/apt/lists/*

RUN python -m pip install --upgrade pip==25.3 \
    && python -m pip install torch==2.9.1+cu128 torchvision==0.24.1+cu128 --extra-index-url https://download.pytorch.org/whl/cu128 \
    && python -m pip install \
        stable-worldmodel==0.1.1 \
        imageio==2.37.2 \
        imageio-ffmpeg==0.6.0 \
        shapely==2.1.2 \
        stable-pretraining==0.1.7 \
        transformers==5.15.1 \
        timm==1.0.22 \
        einops==0.8.1 \
        pymunk==7.3.0 \
        pygame==2.6.1 \
        gymnasium==1.3.0 \
        h5py==3.16.0 \
        hdf5plugin==6.0.0 \
        zstandard==0.25.0 \
        numpy==2.2.6 \
        scipy==1.15.3 \
        scikit-learn==1.7.2 \
        matplotlib==3.10.7 \
        opencv-python-headless==5.0.0.93 \
        loguru==0.7.3 \
        pillow==11.3.0

WORKDIR /app
COPY nig_cwm /app/nig_cwm

ENV PYTHONPATH=/app \
    SDL_VIDEODRIVER=dummy \
    HF_HUB_OFFLINE=1 \
    PYTHONUNBUFFERED=1 \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility
