#!/bin/bash
# Headless COS startup script for NIG-CWM Stage 1 on smolwam-l4.
set -euo pipefail

project="predictive-state-learning"
registry="us-central1-docker.pkg.dev"
sdk="gcr.io/google.com/cloudsdktool/google-cloud-cli@sha256:558671688c91ef65a29b78feccc09f33096aa976ff7b47d61c863e355469a583"
sdk_ca="/etc/ssl/certs/ca-certificates.crt"
sdk_python="/usr/lib/google-cloud-sdk/platform/bundledpythonunix/bin/python3"
bucket_name="predictive-state-learning-p1-artifacts"
bucket="gs://$bucket_name"

meta() {
  curl --fail --silent --show-error --max-time 10 -H 'Metadata-Flavor: Google' \
    "http://metadata.google.internal/computeMetadata/v1/instance/attributes/$1"
}

run=$(meta psl-run)
image=$(meta psl-image)
weights_uri=$(meta psl-weights-uri)
weights_sha=$(meta psl-weights-sha256)
config_uri=$(meta psl-config-uri)
h5_uri=$(meta psl-h5-uri)
h5_sha=$(meta psl-h5-sha256)
code_uri=$(meta psl-code-uri)
code_sha=$(meta psl-code-sha256)

work="/var/lib/psl-$run"
mkdir -p "$work/inputs" "$work/out" "$work/code"
umask 077
export DOCKER_CONFIG="$work/docker-config"
mkdir -p "$DOCKER_CONFIG"
exec > >(tee -a "$work/bootstrap.log") 2>&1

gcs_put() {
  local src_file="$1"
  local obj_key="$2"
  docker run --rm --network host -v "$work:$work:ro" --env "SSL_CERT_FILE=$sdk_ca" \
    --entrypoint "$sdk_python" "$sdk" -c '
import json, sys
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

bucket, key, src = sys.argv[1], sys.argv[2], Path(sys.argv[3])
tok_req = Request(
    "http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token",
    headers={"Metadata-Flavor": "Google"},
)
with urlopen(tok_req, timeout=10) as r:
    token = json.load(r)["access_token"]
q = urlencode({"uploadType": "media", "name": key, "ifGenerationMatch": 0})
url = f"https://storage.googleapis.com/upload/storage/v1/b/{bucket}/o?{q}"
headers = {
    "Authorization": f"Bearer {token}",
    "Content-Type": "application/octet-stream",
    "Content-Length": str(src.stat().st_size),
}
with src.open("rb") as f, urlopen(Request(url, data=f, headers=headers, method="POST"), timeout=600) as resp:
    res = json.load(resp)
if res.get("name") != key or int(res.get("size", -1)) != src.stat().st_size:
    raise RuntimeError(f"Upload verification mismatch: {res}")
gen, sz = res["generation"], res["size"]
print(f"uploaded gs://{bucket}/{key}#{gen} ({sz} B)")
' "$bucket_name" "$obj_key" "$src_file"
}

cleanup_log() {
  code=$?
  set +e
  gcs_put "$work/bootstrap.log" "runs/$run/bootstrap.log" || true
  docker run --rm --network host --entrypoint gcloud "$sdk" logging write psl-p1 \
    "stage1 terminal run=$run exit=$code" --project="$project" --quiet || true
}
trap cleanup_log EXIT

systemctl start gcr-online.target docker.socket
systemctl is-active --quiet gcr-online.target
systemctl is-active --quiet docker.socket

docker pull "$sdk"
docker run --rm --network host --entrypoint gcloud "$sdk" logging write psl-p1 \
  "stage1 bootstrap started run=$run" --project="$project" --quiet

# Install GPU driver & configure NVIDIA container runtime
cos-extensions install gpu -- -version=580.178.04
mkdir -p /etc/cdi
nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml
nvidia-ctk runtime configure --runtime=docker
systemctl restart docker
docker-credential-gcr configure-docker --registries "$registry"
docker pull "$image"

# Download pinned inputs & code bundle from GCS by exact generation (no objects.list) and verify SHA-256
docker run --rm --network host -v "$work:$work" --env "SSL_CERT_FILE=$sdk_ca" \
  --entrypoint gcloud "$sdk" storage cp "$weights_uri" "$work/inputs/weights.pt" --quiet
docker run --rm --network host -v "$work:$work" --env "SSL_CERT_FILE=$sdk_ca" \
  --entrypoint gcloud "$sdk" storage cp "$config_uri" "$work/inputs/config.json" --quiet
docker run --rm --network host -v "$work:$work" --env "SSL_CERT_FILE=$sdk_ca" \
  --entrypoint gcloud "$sdk" storage cp "$h5_uri" "$work/inputs/pusht_expert_train.h5.zst" --quiet
docker run --rm --network host -v "$work:$work" --env "SSL_CERT_FILE=$sdk_ca" \
  --entrypoint gcloud "$sdk" storage cp "$code_uri" "$work/inputs/nig_cwm_code.tar.gz" --quiet

printf "%s  %s\n" "$weights_sha" "$work/inputs/weights.pt" | sha256sum --check
printf "%s  %s\n" "$h5_sha" "$work/inputs/pusht_expert_train.h5.zst" | sha256sum --check
printf "%s  %s\n" "$code_sha" "$work/inputs/nig_cwm_code.tar.gz" | sha256sum --check
tar --no-same-owner -xzf "$work/inputs/nig_cwm_code.tar.gz" -C "$work/code"
test -d "$work/code/nig_cwm/stage1"

docker run --rm --network host --entrypoint gcloud "$sdk" logging write psl-p1 \
  "stage1 inputs verified run=$run" --project="$project" --quiet

# Execute Stage 1 inside isolated GPU container (--network=none), mounting verified nig_cwm code
rc=0
docker run --rm \
  --name "$run-exec" \
  --runtime=nvidia \
  --network=none \
  --shm-size=4g \
  -e NVIDIA_VISIBLE_DEVICES=nvidia.com/gpu=all \
  -v "$work:$work" \
  -v "$work/code/nig_cwm:/app/nig_cwm:ro" \
  "$image" \
  python3 -m nig_cwm.stage1.run_stage1 \
    --weights "$work/inputs/weights.pt" \
    --config "$work/inputs/config.json" \
    --h5-zst "$work/inputs/pusht_expert_train.h5.zst" \
    --out-dir "$work/out" \
  >"$work/out/runtime.log" 2>&1 || rc=$?

docker run --rm --network host --entrypoint gcloud "$sdk" logging write psl-p1 \
  "stage1 container rc=$rc run=$run" --project="$project" --quiet || true
if (( rc != 0 )) && [[ -f "$work/out/runtime.log" ]]; then
  tail_msg=$(tail -n 25 "$work/out/runtime.log" | tr '\n' '|' | head -c 1800)
  docker run --rm --network host --entrypoint gcloud "$sdk" logging write psl-p1 \
    "stage1 runtime tail run=$run: $tail_msg" --project="$project" --quiet || true
fi

# Package output bundle & SHA-256 receipt
tar -czf "$work/stage1_bundle.tar.gz" -C "$work/out" .
docker run --rm --network host -v "$work:$work" \
  --entrypoint "$sdk_python" "$sdk" \
  -c '
import hashlib, json, sys
from pathlib import Path
work = Path(sys.argv[1])
run, image, rc = sys.argv[2], sys.argv[3], int(sys.argv[4])
def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        while b := f.read(8 * 1024 * 1024):
            h.update(b)
    return h.hexdigest()
files = {}
for rel in ("stage1_bundle.tar.gz", "out/preflight_diagnostics.json", "out/stage1_results.json", "out/gate0_summary.json", "out/runtime.log", "inputs/weights.pt", "inputs/pusht_expert_train.h5.zst", "inputs/nig_cwm_code.tar.gz"):
    p = work / rel
    if p.is_file():
        files[rel] = {"bytes": p.stat().st_size, "sha256": sha(p)}
(work / "receipt.json").write_text(json.dumps({"run_id": run, "image": image, "exit_code": rc, "files": files}, indent=2) + "\n")
' "$work" "$run" "$image" "$rc"

gcs_put "$work/stage1_bundle.tar.gz" "runs/$run/stage1_bundle.tar.gz"
gcs_put "$work/receipt.json" "runs/$run/receipt.json"
if [[ -f "$work/out/preflight_diagnostics.json" ]]; then
  gcs_put "$work/out/preflight_diagnostics.json" "runs/$run/preflight_diagnostics.json"
fi
if [[ -f "$work/out/gate0_summary.json" ]]; then
  gcs_put "$work/out/gate0_summary.json" "runs/$run/gate0_summary.json"
fi
if [[ -f "$work/out/stage1_results.json" ]]; then
  gcs_put "$work/out/stage1_results.json" "runs/$run/stage1_results.json"
fi
if [[ -f "$work/out/runtime.log" ]]; then
  gcs_put "$work/out/runtime.log" "runs/$run/runtime.log"
fi

exit "$rc"
