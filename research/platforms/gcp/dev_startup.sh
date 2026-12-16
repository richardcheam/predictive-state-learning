#!/bin/bash
# COS host only. Developer attaches separately. No scientific command runs.
set -euo pipefail
systemctl start gcr-online.target docker.socket
timeout 600 cos-extensions install gpu -- -version=580.178.04
mkdir -p /etc/cdi /var/lib/psl-dev
nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml
nvidia-ctk runtime configure --runtime=docker
systemctl restart docker
docker-credential-gcr configure-docker --registries us-central1-docker.pkg.dev
touch /var/lib/psl-dev/driver-ready
