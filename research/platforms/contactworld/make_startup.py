"""Generate the private COS entrypoint from the validated platform startup, never edit P1."""

import re
import sys
from pathlib import Path


def generate(image, q1=False):
    if not re.fullmatch(
        r"us-central1-docker\.pkg\.dev/predictive-state-learning/psl-smolwam/contactworld@sha256:[0-9a-f]{64}",
        image,
    ):
        raise ValueError("Expected immutable ContactWorld image")
    base = (Path(__file__).parent.parent / "smolwam" / "cos_startup.sh").read_text()
    before = base[: base.index("image=")]
    body = base[base.index("sdk=gcr") : base.index("    result=0")]
    body = body.replace(
        "  local reference",
        """  [[ $mode == gpu && $run == psl-cw-peg-* ]] || return 1
  local remaining=$(( deadline - $(date +%s) ))
  (( remaining > 5340 && remaining <= 7140 )) || return 1
  local reference""",
        1,
    )
    body = body.replace("reserve=1440", "reserve=5340", 1)
    if q1:
        body = (
            body.replace("psl-cw-peg-*", "psl-cw-peg-q1-*")
            .replace("5340", "1920")
            .replace("7140", "2640")
        )
    return (
        before
        + "image="
        + image
        + "\n"
        + body
        + """    result=0
    python3 -u supervisor/worker.py || result=$?
    timeout 20 gcloud logging write psl-p1 "supervisor terminal run=$P1_RUN exit=$result" --project="$P1_PROJECT" || true
    exit "$result"
  '
setup_budget docker cp "$work/docker-client" "$app:/usr/local/bin/docker"
timeout "$(( deadline - $(date +%s) - 60 ))" docker start --attach "$app"
publish_bootstrap
"""
    )


if __name__ == "__main__":
    print(generate(sys.argv[1], q1=sys.argv[2:] == ["--q1"]), end="")
