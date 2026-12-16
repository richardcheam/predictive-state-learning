"""Operator-side Google Drive archival, checksum verification and restore checks."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

REMOTE_ROOT = "psl-gdrive:predictive-state-learning"
EXCLUDES = (".DS_Store", "._*")
TRANSFER_FLAGS = (
    "--immutable",
    "--checksum",
    "--exclude",
    ".DS_Store",
    "--exclude",
    "._*",
    "--drive-chunk-size",
    "64M",
    "--transfers",
    "4",
    "--checkers",
    "8",
    "--tpslimit",
    "8",
    "--tpslimit-burst",
    "8",
    "--fast-list",
)


def validate_subpath(subpath: str) -> str:
    cleaned = subpath.strip("/")
    if (
        not cleaned
        or subpath.startswith("/")
        or ".." in cleaned.split("/")
        or not re.fullmatch(r"[A-Za-z0-9._/-]+", cleaned)
    ):
        raise ValueError(f"Invalid archive subpath: {subpath!r}")
    return cleaned


def remote_uri(subpath: str) -> str:
    return f"{REMOTE_ROOT}/{validate_subpath(subpath)}"


def sha256_file(path: Path) -> tuple[int, str]:
    h = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        while True:
            chunk = stream.read(1024 * 1024)
            if not chunk:
                break
            size += len(chunk)
            h.update(chunk)
    return size, h.hexdigest()


def freeze(name: str, src_dir: Path, out_dir: Path) -> dict:
    if not re.fullmatch(r"[A-Za-z0-9._-]+", name):
        raise ValueError(f"Invalid manifest bundle name: {name!r}")
    if not src_dir.is_dir():
        raise ValueError(f"Missing source directory: {src_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    entries = []
    for root, _, filenames in os.walk(src_dir):
        for filename in filenames:
            if filename == ".DS_Store" or filename.startswith("._"):
                continue
            path = Path(root) / filename
            if not path.is_file():
                continue
            rel = path.relative_to(src_dir).as_posix()
            size, digest = sha256_file(path)
            entries.append((rel, size, digest))

    entries.sort(key=lambda item: item[0])
    sha_path = out_dir / f"{name}.sha256"
    sha_path.write_text(
        "".join(f"{digest}  {rel}\n" for rel, _, digest in entries), encoding="utf-8"
    )
    total_bytes = sum(size for _, size, _ in entries)
    manifest = {
        "bundle": name,
        "source": str(src_dir),
        "file_count": len(entries),
        "total_bytes": total_bytes,
        "sha256sums_file": sha_path.name,
        "sha256sums_sha256": sha256_file(sha_path)[1],
        "files": [
            {"path": rel, "bytes": size, "sha256": digest}
            for rel, size, digest in entries
        ],
    }
    manifest_path = out_dir / f"{name}.manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    top_level = {}
    for rel, size, _ in entries:
        top = rel.split("/", 1)[0] if "/" in rel else "."
        bucket = top_level.setdefault(top, {"files": 0, "bytes": 0})
        bucket["files"] += 1
        bucket["bytes"] += size

    summary = {
        "bundle": name,
        "source": str(src_dir),
        "file_count": len(entries),
        "total_bytes": total_bytes,
        "sha256sums_sha256": manifest["sha256sums_sha256"],
        "manifest_sha256": sha256_file(manifest_path)[1],
        "top_level": top_level,
    }
    (out_dir / f"{name}.summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def upload_cmd(src: Path, remote_subpath: str, *, dry_run: bool = False) -> list[str]:
    cmd = ["rclone", "copy", str(src), remote_uri(remote_subpath), *TRANSFER_FLAGS]
    if dry_run:
        cmd.append("--dry-run")
    return cmd


def verify_cmd(src: Path, remote_subpath: str) -> list[str]:
    return [
        "rclone",
        "check",
        str(src),
        remote_uri(remote_subpath),
        "--checksum",
        "--exclude",
        ".DS_Store",
        "--exclude",
        "._*",
        "--fast-list",
        "--one-way",
    ]


def restore_check(items: list[dict], *, fetcher=None) -> list[dict]:
    def default_fetch(uri: str, dest: Path) -> None:
        subprocess.run(["rclone", "copyto", uri, str(dest)], check=True, timeout=300)

    fetch = fetcher or default_fetch
    results = []
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for index, item in enumerate(items):
            subpath = validate_subpath(item["remote_subpath"])
            expected = item["expected_sha256"].lower()
            if not re.fullmatch(r"[a-f0-9]{64}", expected):
                raise ValueError(f"Invalid SHA-256 expectation: {expected!r}")
            dest = root / f"{index}_{Path(subpath).name}"
            fetch(remote_uri(subpath), dest)
            actual_bytes, actual_sha = sha256_file(dest)
            if actual_sha != expected:
                raise ValueError(
                    f"Restore SHA-256 mismatch for {subpath}: expected {expected}, got {actual_sha}"
                )
            results.append(
                {
                    "remote_subpath": subpath,
                    "bytes": actual_bytes,
                    "sha256": actual_sha,
                    "verified": True,
                }
            )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)

    p_freeze = sub.add_parser("freeze")
    p_freeze.add_argument("name")
    p_freeze.add_argument("src_dir", type=Path)
    p_freeze.add_argument("out_dir", type=Path)

    p_upload = sub.add_parser("upload")
    p_upload.add_argument("src", type=Path)
    p_upload.add_argument("remote_subpath")
    p_upload.add_argument("--dry-run", action="store_true")

    p_verify = sub.add_parser("verify")
    p_verify.add_argument("src", type=Path)
    p_verify.add_argument("remote_subpath")

    p_restore = sub.add_parser("restore-check")
    p_restore.add_argument("spec_json", type=Path)

    args = parser.parse_args()
    if args.action == "freeze":
        print(json.dumps(freeze(args.name, args.src_dir, args.out_dir), indent=2))
    elif args.action == "upload":
        subprocess.run(
            upload_cmd(args.src, args.remote_subpath, dry_run=args.dry_run), check=True
        )
    elif args.action == "verify":
        subprocess.run(verify_cmd(args.src, args.remote_subpath), check=True)
    else:
        spec = json.loads(args.spec_json.read_text(encoding="utf-8"))
        print(json.dumps(restore_check(spec), indent=2))
