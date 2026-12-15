FROM nvidia/cuda:11.8.0-devel-ubuntu20.04@sha256:be2096fa6eac084b3b040369cc59af328eaecf5eedb45a65bfda96b24245fef1
SHELL ["/bin/bash","-euo","pipefail","-c"]
ENV DEBIAN_FRONTEND=noninteractive PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_CACHE_DIR=1 PIP_DEFAULT_TIMEOUT=120 MAX_JOBS=1 OMP_NUM_THREADS=1 TORCH_CUDA_ARCH_LIST=8.9 NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics
RUN rm -f /etc/apt/sources.list.d/*.list && for suite in focal focal-updates focal-security; do echo "deb https://snapshot.ubuntu.com/ubuntu/20250601T000000Z/ $suite main universe restricted multiverse"; done >/etc/apt/sources.list && apt-get -o Acquire::Retries=3 -o Acquire::Check-Valid-Until=false update && apt-get install -y --no-install-recommends build-essential libeigen3-dev libgl1 libglx0 libegl1 libglib2.0-0 libsm6 libxext6 libxrender1 libxrandr2 libxi6 libxinerama1 libxcursor1 libvulkan1 vulkan-tools libgomp1 libtinfo6 libtk8.6 libxfixes3 ffmpeg git libusb-1.0-0 && dpkg-query -W >/opt/packages.tsv && rm -rf /var/lib/apt/lists/*
COPY python.tgz boot.lock deps.lock /opt/
ENV PATH=/opt/python/bin:${PATH} LD_LIBRARY_PATH=/opt/python/lib:${LD_LIBRARY_PATH} MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
RUN cd /opt && echo "5ae36825492372554c02708bdd26b8dcd57e3dbf34b3d6d599ad91d93540b2b7  python.tgz" | sha256sum -c - && tar xzf python.tgz && python -V && python -m pip install --require-hashes -r boot.lock
ENV CC=gcc CXX=g++ LDSHARED="g++ -shared"
RUN cd /opt && python -m pip wheel --no-build-isolation --require-hashes --no-deps -w /tmp/wheels -r deps.lock && sha256sum /tmp/wheels/* > /opt/wheels.sha256 && python -m pip install --no-index --no-deps --force-reinstall /tmp/wheels/*.whl && python -m pip check && python -m pip freeze >/opt/installed.txt && rm -rf /tmp/wheels
