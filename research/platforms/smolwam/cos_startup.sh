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
validate_launch() {
  local run=$1 deadline=$2 bundle=$3 bundle_sha=$4 inputs=$5 inputs_sha=$6 mode=$7
  [[ $run =~ ^[a-z][a-z0-9-]{0,62}$ && $deadline =~ ^[1-9][0-9]{9}$ ]] || return 1
  [[ $mode == gpu || ( $mode == p2 && $run == psl-p2a-* ) || ( $mode == probe && $run == psl-cos-probe-* ) || ( $mode == branching && $run == psl-branch-* ) ]] || return 1
  local reference
  for reference in "$bundle" "$inputs"; do
    [[ $reference =~ ^gs://predictive-state-learning-p1-artifacts/inputs/[A-Za-z0-9._/-]+#[1-9][0-9]*$ ]] || return 1
  done
  if [[ $mode == branching ]]; then
    [[ $inputs == "$bucket/inputs/psl-p1-smoke-20261213/inputs.tar.gz#1797123924460082" &&
       $inputs_sha == 7e5c2ef26e54579d166d6779db7c15996c3b7b89c47d20670de626e8088740f1 ]] || return 1
    local remaining=$(( deadline - $(date +%s) ))
    (( remaining > 0 && remaining <= 2640 )) || return 1
  fi
  [[ $bundle_sha =~ ^[a-f0-9]{64}$ && $inputs_sha =~ ^[a-f0-9]{64}$ ]]
}
if [[ ${1:-} == --validate-launch ]]; then
  shift
  [[ $# == 7 ]] && validate_launch "$@"
  exit $?
fi
run=$(meta psl-run)
# Queued launches receive the provider-derived absolute time only after RUNNING.
# Guests do not use a local boot clock to manufacture a later kill time.
if [[ $(meta psl-lifecycle 2>/dev/null || true) == allocation-relative ]]; then
  for (( attempt=0; attempt<24; attempt++ )); do
    deadline=$(meta psl-deadline 2>/dev/null || true)
    [[ -z $deadline ]] || break
    sleep 5
  done
  [[ ${deadline:-} =~ ^[1-9][0-9]{9}$ ]] ||
    { echo "Missing operator-confirmed provider deletion timestamp" >&2; exit 1; }
else
  deadline=$(meta psl-deadline)
fi
bundle=$(meta psl-bundle)
bundle_sha=$(meta psl-bundle-sha256)
inputs=$(meta psl-inputs)
inputs_sha=$(meta psl-inputs-sha256)
mode=$(meta psl-mode)
validate_launch "$run" "$deadline" "$bundle" "$bundle_sha" "$inputs" "$inputs_sha" "$mode" ||
  { echo "Invalid launch metadata" >&2; exit 1; }
reserve=1440
if [[ $mode == probe ]]; then reserve=180; fi
if [[ $mode == p2 ]]; then
  (( deadline > $(date +%s) && deadline - $(date +%s) <= 3540 ))
  reserve=600
fi
if [[ $mode == branching ]]; then
  (( deadline > $(date +%s) && deadline - $(date +%s) <= 2640 ))
  reserve=1500
fi
host_profile=$(meta psl-host-profile 2>/dev/null || true)
[[ -z $host_profile || ( $host_profile == g4-fractional && $mode == branching ) ]] || exit 1
sdk_python=/usr/lib/google-cloud-sdk/platform/bundledpythonunix/bin/python3
sdk_ca=/etc/ssl/certs/ca-certificates.crt
work="/var/lib/psl-$run"
mkdir "$work"
umask 077
export DOCKER_CONFIG="$work/docker-config"
mkdir "$DOCKER_CONFIG"
meta psl-storage-client >"$work/object_storage.py"
exec > >(tee -a "$work/bootstrap.log") 2>&1
test -s "$work/object_storage.py"

app="$run-supervisor"
publish_bootstrap() {
  local source="$work/bootstrap.log"
  if [[ $mode == branching ]]; then
    source="$work/bootstrap-upload.log"
    head -c 16777150 "$work/bootstrap.log" >"$source"
    if (( $(wc -c <"$work/bootstrap.log") > 16777150 )); then
      printf "\n[bootstrap evidence truncated at 16 MiB cap]\n" >>"$source"
    fi
  fi
  timeout 20 docker run --rm --network host -v "$work:$work:ro" --env "SSL_CERT_FILE=$sdk_ca" --entrypoint "$sdk_python" "$sdk" \
    "$work/object_storage.py" put "$bucket/runs/$run/bootstrap.log" "$source"
}
sdk_ready=false
report_failure() {
  code=$?
  if (( code != 0 )) && "$sdk_ready"; then
    timeout 20 docker run --rm --network host --entrypoint gcloud "$sdk" logging write \
      psl-p1 "bootstrap or supervisor failed run=$run exit=$code" --project="$project" || true
    publish_bootstrap || true
  fi
}
trap report_failure EXIT

setup_budget() {
  local remaining=$(( deadline - $(date +%s) - reserve ))
  (( remaining > 0 )) || return 1
  timeout "$remaining" "$@"
}
for binary in docker systemctl timeout; do
  command -v "$binary" >/dev/null
done
setup_budget systemctl start gcr-online.target docker.socket
setup_budget systemctl is-active --quiet gcr-online.target
setup_budget systemctl is-active --quiet docker.socket
setup_budget docker pull "$sdk"
sdk_ready=true
setup_budget docker run --rm --network host --entrypoint gcloud "$sdk" logging write \
  psl-p1 "bootstrap started run=$run" --project="$project"
if [[ $mode != probe ]]; then
  driver_version=580.178.04
  if [[ $host_profile == g4-fractional ]]; then driver_version=580.126.09-grid-gcp; fi
  setup_budget cos-extensions install gpu -- "-version=$driver_version"
  mkdir -p /etc/cdi
  setup_budget nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml
  {
    cat /etc/cdi/nvidia.yaml
    ls -l /dev/nvidia* /dev/dri/* /var/lib/nvidia/lib64
    find /var/lib/nvidia /etc/glvnd /usr/share/glvnd -name '*nvidia*.json' -print
  } >"$work/graphics-host.log" 2>&1 || true
  setup_budget nvidia-ctk runtime configure --runtime=docker
  setup_budget systemctl restart docker
  setup_budget docker-credential-gcr configure-docker --registries "$registry"
  setup_budget docker pull "$image"
fi
setup_budget docker run --rm --entrypoint cat "$builder" /usr/bin/docker >"$work/docker-client"
chmod 0755 "$work/docker-client"

# The trusted supervisor alone receives the Docker socket. Evaluation containers have no network or socket.
setup_budget docker create --name "$app" --network host --entrypoint bash \
  --env "SSL_CERT_FILE=$sdk_ca" --env "P1_MODE=$mode" --env "P1_RESERVE=$reserve" \
  --env "P1_HOST_PROFILE=$host_profile" --env "P1_WORK=$work" --env "P1_RUN=$run" --env "P1_DEADLINE=$deadline" \
  --env "P1_IMAGE=$image" --env "P1_BUCKET=$bucket" --env "P1_PROJECT=$project" \
  --env "P1_BUNDLE=$bundle" --env "P1_BUNDLE_SHA=$bundle_sha" \
  --env "P1_INPUTS=$inputs" --env "P1_INPUTS_SHA=$inputs_sha" \
  -v /var/run/docker.sock:/var/run/docker.sock -v "$work:$work" "$sdk" -ec '
    set -euo pipefail
    export PATH="/usr/lib/google-cloud-sdk/platform/bundledpythonunix/bin:$PATH"
    test -s "$SSL_CERT_FILE"
    cd "$P1_WORK"
    docker version --format "{{.Server.Version}}"
    remaining() { test "$(( P1_DEADLINE - $(date +%s) ))" -gt "$P1_RESERVE"; }
    transfer() {
      remaining
      timeout "$(( P1_DEADLINE - $(date +%s) - P1_RESERVE ))" python3 object_storage.py get "$1" "$2"
      printf "%s  %s\n" "$3" "$2" | sha256sum --check
    }
    transfer "$P1_BUNDLE" supervisor.tar.gz "$P1_BUNDLE_SHA"
    transfer "$P1_INPUTS" inputs.tar.gz "$P1_INPUTS_SHA"
    mkdir supervisor inputs
    tar --no-same-owner -xzf supervisor.tar.gz -C supervisor
    tar --no-same-owner -xzf inputs.tar.gz -C inputs
    remaining
    (cd inputs && sha256sum --check SHA256SUMS)
    python3 - "$P1_RUN" "$P1_MODE" <<PYRUN
import json, sys
from pathlib import Path
data = json.loads(Path("inputs/run.json").read_text())
data["staged_manifest_run_id"] = data["run_id"]
data["run_id"] = sys.argv[1]
if sys.argv[2] == "p2":
    data.update(protocol="P2-A de37d40", scientific_objective="Incomplete-objective diagnostics",
                max_duration_minutes=59, gross_budget_usd_equivalent=1.25, zone=None)
if sys.argv[2] == "branching":
    data.update(protocol="Compression feasibility d3612f6", scientific_objective="Same-state comparator headroom",
                max_duration_minutes=45, gross_budget_usd_equivalent=1.15, zone=None)
Path("execution-manifest.json").write_text(json.dumps(data, indent=2))
PYRUN
    bundle_target="$P1_BUCKET/runs/$P1_RUN"
    gcloud logging write psl-p1 "inputs verified run=$P1_RUN" --project="$P1_PROJECT"
    result=0
    options=()
    if [[ $P1_MODE == probe ]]; then
      options+=(--probe-fixtures "$P1_WORK/inputs")
    else
      options+=(--diagnose-graphics)
      if [[ $P1_MODE == p2 ]]; then options+=(--p2); fi
      if [[ $P1_MODE == branching ]]; then options+=(--branching); fi
      if [[ $P1_HOST_PROFILE == g4-fractional ]]; then
        options+=(--branching-g4-reference "$P1_WORK/supervisor/l4-engineering-anchor.json")
      fi
    fi
    python3 -u supervisor/session.py --run-id "$P1_RUN" --image "$P1_IMAGE" \
      --model "$P1_WORK/inputs/model" --vae "$P1_WORK/inputs/Wan2.1_VAE.pth" \
      --assets "$P1_WORK/inputs/assets" --out "$P1_WORK/result" --manifest "$P1_WORK/execution-manifest.json" \
      --target "$bundle_target" --deadline "$P1_DEADLINE" "${options[@]}" || result=$?
    timeout 20 gcloud logging write psl-p1 "supervisor terminal run=$P1_RUN exit=$result" --project="$P1_PROJECT" || true
    exit "$result"
  '
setup_budget docker cp "$work/docker-client" "$app:/usr/local/bin/docker"
timeout "$(( deadline - $(date +%s) - 60 ))" docker start --attach "$app"
publish_bootstrap
