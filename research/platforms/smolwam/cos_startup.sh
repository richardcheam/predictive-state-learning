#!/bin/bash
# Fixed startup entry point. Run metadata supplies only data and immutable input references.
set -euo pipefail

project=predictive-state-learning
registry=us-central1-docker.pkg.dev
image=$registry/$project/psl-smolwam/smolwam@sha256:d8b5b908bd28d7edb3d31fd1a8124d38fc733118a97fe9146b70bcd7cf96f225
sdk=gcr.io/google.com/cloudsdktool/google-cloud-cli@sha256:558671688c91ef65a29b78feccc09f33096aa976ff7b47d61c863e355469a583
builder=gcr.io/cloud-builders/docker@sha256:4af50b51722e82fc3455448de14935a8d9086d4df84260c51cc9ff98f3b4f72d
bucket=gs://predictive-state-learning-p1-artifacts
meta() {
  curl --fail --silent --show-error --max-time 10 -H 'Metadata-Flavor: Google' \
    "http://metadata.google.internal/computeMetadata/v1/instance/attributes/$1"
}
run=$(meta psl-run)
deadline=$(meta psl-deadline)
[[ $run =~ ^[a-z][a-z0-9-]{0,62}$ && $deadline =~ ^[0-9]{10}$ ]]
work="/var/lib/psl-$run"
mkdir "$work"
umask 077
export DOCKER_CONFIG="$work/docker-config"
mkdir "$DOCKER_CONFIG"
meta psl-storage-client >"$work/object_storage.py"
exec > >(tee -a "$work/bootstrap.log") 2>&1

app="$run-supervisor"
sdk_ready=false
report_failure() {
  code=$?
  if (( code != 0 )) && "$sdk_ready"; then
    timeout 20 docker run --rm --network host --entrypoint gcloud "$sdk" logging write \
      psl-p1 "bootstrap or supervisor failed run=$run exit=$code" --project="$project" || true
    timeout 20 docker run --rm --network host -v "$work:$work:ro" --entrypoint /usr/lib/google-cloud-sdk/platform/bundledpythonunix/bin/python3 "$sdk" \
      "$work/object_storage.py" put "$bucket/runs/$run/bootstrap.log" "$work/bootstrap.log" || true
  fi
}
trap report_failure EXIT

setup_budget() {
  local remaining=$(( deadline - $(date +%s) - 1440 ))
  (( remaining > 0 )) || return 1
  timeout "$remaining" "$@"
}
for binary in docker docker-credential-gcr cos-extensions nvidia-ctk systemctl timeout; do
  command -v "$binary" >/dev/null
done
setup_budget systemctl start gcr-online.target docker.socket
setup_budget systemctl is-active --quiet gcr-online.target
setup_budget systemctl is-active --quiet docker.socket
setup_budget docker pull "$sdk"
sdk_ready=true
setup_budget docker run --rm --network host --entrypoint gcloud "$sdk" logging write \
  psl-p1 "bootstrap started run=$run" --project="$project"
setup_budget cos-extensions install gpu -- -version=580.178.04
mkdir -p /etc/cdi
setup_budget nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml
setup_budget nvidia-ctk runtime configure --runtime=docker
setup_budget systemctl restart docker
setup_budget docker-credential-gcr configure-docker --registries "$registry"
setup_budget docker pull "$image"
setup_budget docker run --rm --entrypoint cat "$builder" /usr/bin/docker >"$work/docker-client"
chmod 0755 "$work/docker-client"

bundle=$(meta psl-bundle)
bundle_sha=$(meta psl-bundle-sha256)
inputs=$(meta psl-inputs)
inputs_sha=$(meta psl-inputs-sha256)
for input in "$bundle" "$inputs"; do
  [[ $input =~ ^gs://predictive-state-learning-p1-artifacts/inputs/[A-Za-z0-9._/-]+#[0-9]+$ ]]
done
[[ $bundle_sha =~ ^[a-f0-9]{64}$ && $inputs_sha =~ ^[a-f0-9]{64}$ ]]

# The trusted supervisor alone receives the Docker socket. Evaluation containers have no network or socket.
setup_budget docker create --name "$app" --network host --entrypoint bash \
  --env "P1_WORK=$work" --env "P1_RUN=$run" --env "P1_DEADLINE=$deadline" \
  --env "P1_IMAGE=$image" --env "P1_BUCKET=$bucket" --env "P1_PROJECT=$project" \
  --env "P1_BUNDLE=$bundle" --env "P1_BUNDLE_SHA=$bundle_sha" \
  --env "P1_INPUTS=$inputs" --env "P1_INPUTS_SHA=$inputs_sha" \
  -v /var/run/docker.sock:/var/run/docker.sock -v "$work:$work" "$sdk" -ec '
    set -euo pipefail
    export PATH="/usr/lib/google-cloud-sdk/platform/bundledpythonunix/bin:$PATH"
    cd "$P1_WORK"
    docker version --format "{{.Server.Version}}"
    remaining() { test "$(( P1_DEADLINE - $(date +%s) ))" -gt 1440; }
    transfer() {
      remaining
      timeout "$(( P1_DEADLINE - $(date +%s) - 1440 ))" python3 object_storage.py get "$1" "$2"
      printf "%s  %s\n" "$3" "$2" | sha256sum --check
    }
    transfer "$P1_BUNDLE" supervisor.tar.gz "$P1_BUNDLE_SHA"
    transfer "$P1_INPUTS" inputs.tar.gz "$P1_INPUTS_SHA"
    mkdir supervisor inputs
    tar --no-same-owner -xzf supervisor.tar.gz -C supervisor
    tar --no-same-owner -xzf inputs.tar.gz -C inputs
    remaining
    (cd inputs && sha256sum --check SHA256SUMS)
    python3 - "$P1_RUN" <<PYRUN
import json, sys
from pathlib import Path
data = json.loads(Path("inputs/run.json").read_text())
data["staged_manifest_run_id"] = data["run_id"]
data["run_id"] = sys.argv[1]
Path("execution-manifest.json").write_text(json.dumps(data, indent=2))
PYRUN
    bundle_target="$P1_BUCKET/runs/$P1_RUN"
    gcloud logging write psl-p1 "inputs verified run=$P1_RUN" --project="$P1_PROJECT"
    result=0
    python3 -u supervisor/session.py --run-id "$P1_RUN" --image "$P1_IMAGE" \
      --model "$P1_WORK/inputs/model" --vae "$P1_WORK/inputs/Wan2.1_VAE.pth" \
      --assets "$P1_WORK/inputs/assets" --out "$P1_WORK/result" --manifest "$P1_WORK/execution-manifest.json" \
      --target "$bundle_target" --deadline "$P1_DEADLINE" || result=$?
    timeout 20 gcloud logging write psl-p1 "supervisor terminal run=$P1_RUN exit=$result" --project="$P1_PROJECT" || true
    exit "$result"
  '
setup_budget docker cp "$work/docker-client" "$app:/usr/local/bin/docker"
timeout "$(( deadline - $(date +%s) - 60 ))" docker start --attach "$app"
timeout 20 docker run --rm --network host -v "$work:$work:ro" --entrypoint /usr/lib/google-cloud-sdk/platform/bundledpythonunix/bin/python3 "$sdk" \
  "$work/object_storage.py" put "$bucket/runs/$run/bootstrap.log" "$work/bootstrap.log"
