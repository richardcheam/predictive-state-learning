"""Use the qualified COS trust, exact-object and driver path with Taco limits."""

from pathlib import Path
import re, sys


def generate(image):
    if not re.fullmatch(
        r"us-central1-docker\.pkg\.dev/predictive-state-learning/psl-smolwam/taco@sha256:[a-f0-9]{64}",
        image,
    ):
        raise ValueError("Taco digest")
    source = (
        Path(__file__).resolve().parents[1] / "smolwam/cos_startup.sh"
    ).read_text()
    source = (
        source[: source.index("image=")]
        + "image="
        + image
        + "\n"
        + source[source.index("sdk=gcr") :]
    )
    source = (
        source[: source.index("    options=()")]
        + """    python3 -u supervisor/worker.py || result=$?
"""
        + source[
            source.index(
                '    timeout 20 gcloud logging write psl-p1 "supervisor terminal'
            ) :
        ]
    )
    for old, new in [
        (
            "  local reference",
            """  [[ $run =~ ^psl-taco-vitasoy-[0-9]{2}$ && $mode == gpu ]] || return 1
  local span=$(( deadline - $(date +%s) ))
  (( span > 2940 && span <= 5340 )) || return 1
  local reference""",
        ),
        ("reserve=1440", "reserve=2940"),
        (
            "tar --no-same-owner -xzf inputs.tar.gz",
            "tar --no-same-owner -xf inputs.tar.gz",
        ),
    ]:
        if source.count(old) != 1:
            raise RuntimeError(old)
        source = source.replace(old, new)
    return source


if __name__ == "__main__":
    print(generate(sys.argv[1]), end="")
