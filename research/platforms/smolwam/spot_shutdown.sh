#!/bin/bash
# Best-effort terminal evidence. Completed-case receipts remain authoritative.
set -euo pipefail
metadata=http://metadata.google.internal/computeMetadata/v1/instance
meta() { curl --fail --silent --max-time 2 -H 'Metadata-Flavor: Google' "$metadata/$1"; }
[[ $(meta preempted 2>/dev/null || true) == TRUE ]] || exit 0
run=$(meta attributes/psl-run)
[[ $run =~ ^psl-branch-[a-z0-9-]+$ ]] || exit 1
work="/var/lib/psl-$run"
[[ -s $work/object_storage.py ]] || exit 0
scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT
printf 'preempted %s\n' "$(date -u +%FT%TZ)" >"$scratch/status.txt"
shopt -s nullglob
for folder in "$work"/result/libero_10-*; do
  name=${folder##*/}
  mkdir "$scratch/$name"
  for f in status.json trial.json actions.jsonl; do
    if [[ -f $folder/$f ]]; then
      tail -c 131072 "$folder/$f" >"$scratch/$name/$f.tail"
    fi
  done
done
# Snapshot only bounded diagnostics. No scientific rollout is resumed.
archive="$work/spot-preemption.tar.gz"
timeout 5 tar -czf "$archive" -C "$scratch" .
[[ $(wc -c <"$archive") -le 1048576 ]] || exit 1
sdk=gcr.io/google.com/cloudsdktool/google-cloud-cli@sha256:558671688c91ef65a29b78feccc09f33096aa976ff7b47d61c863e355469a583
timeout 15 docker run --pull=never --rm --network host -v "$work:$work:ro" \
  --env SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt \
  --entrypoint /usr/lib/google-cloud-sdk/platform/bundledpythonunix/bin/python3 "$sdk" \
  "$work/object_storage.py" put "gs://predictive-state-learning-p1-artifacts/runs/$run/spot-preemption.tar.gz" "$archive"
