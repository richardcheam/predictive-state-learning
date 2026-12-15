"""Private, anonymous, pinned acquisition on the archive volume."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os, subprocess, urllib.parse
from inputs import select, verify, MODEL, REV


def acquire(base, dest, consume=None):
    files = select(base)
    if len(set(k.casefold() for k in files)) != len(files):
        raise ValueError("case collision")

    def fetch(k):
        kind, path = k.split("/", 1)
        repo = (
            "datasets/xiangxin0923/Taco-assets/resolve/b08187c759cb095bd05bbcb74070e7f75877a20d"
            if kind == "assets"
            else f"xiangxin0923/{MODEL}/resolve/{REV}"
        )
        url = "https://huggingface.co/" + repo + "/" + urllib.parse.quote(path)
        out = dest / k
        out.parent.mkdir(parents=True, exist_ok=True)
        if not out.exists():
            tmp = out.with_name(out.name + ".partial")
            if not tmp.exists() or tmp.stat().st_size != files[k][0]:
                subprocess.run(
                    [
                        "curl",
                        "-q",
                        "--proto",
                        "=https",
                        "-fsSL",
                        "--retry",
                        "3",
                        "--max-time",
                        "1800",
                        "-C",
                        "-",
                        "-o",
                        str(tmp),
                        url,
                    ],
                    check=True,
                )
            verify(dest, {str(tmp.relative_to(dest)): files[k]})
            tmp.rename(out)
        else:
            verify(dest, {k: files[k]})
        if consume:
            consume(k, out)
        print(k, flush=True)

    with ThreadPoolExecutor(1 if consume else 5) as pool:
        list(pool.map(fetch, sorted(files, key=lambda k: -files[k][0])))


if __name__ == "__main__":
    acquire(Path(os.environ["PREP"]), Path(os.environ["D"]))
