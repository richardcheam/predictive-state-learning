"""Operator-side Google Drive archival, SHA-256 audit and restore checks."""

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
    "--drive-skip-gdocs",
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


def checksum_cmd(sha256_file: Path, remote_subpath: str) -> list[str]:
    return [
        "rclone",
        "checksum",
        "sha256",
        str(sha256_file),
        remote_uri(remote_subpath),
        "--fast-list",
    ]


def _default_lsjson(uri: str) -> list[dict]:
    raw = subprocess.check_output(
        [
            "rclone",
            "lsjson",
            "-R",
            "--hash",
            "--hash-type",
            "sha256",
            "--files-only",
            "--fast-list",
            uri,
        ],
        text=True,
        timeout=600,
    )
    return json.loads(raw)


def inventory_audit(
    manifest_json: Path,
    remote_subpath: str,
    out_inventory: Path | None = None,
    *,
    lister=None,
) -> dict:
    subpath = validate_subpath(remote_subpath)
    manifest = json.loads(manifest_json.read_text(encoding="utf-8"))
    expected = {item["path"]: item for item in manifest["files"]}
    remote_items = (lister or _default_lsjson)(remote_uri(subpath))

    seen_paths: set[str] = set()
    seen_ids: set[str] = set()
    dup_paths: list[str] = []
    dup_ids: list[str] = []
    missing_sha: list[str] = []
    mismatched: list[dict] = []
    inventory_files: list[dict] = []

    for item in remote_items:
        path = item["Path"]
        file_id = str(item.get("ID", ""))
        size = int(item["Size"])
        hashes = item.get("Hashes") or {}
        sha = (hashes.get("sha256") or hashes.get("SHA-256") or "").lower()

        if path in seen_paths:
            dup_paths.append(path)
        seen_paths.add(path)
        if file_id:
            if file_id in seen_ids:
                dup_ids.append(file_id)
            seen_ids.add(file_id)
        if not re.fullmatch(r"[a-f0-9]{64}", sha):
            missing_sha.append(path)

        exp = expected.get(path)
        if exp is not None and (size != int(exp["bytes"]) or sha != exp["sha256"].lower()):
            mismatched.append(
                {
                    "path": path,
                    "expected_bytes": int(exp["bytes"]),
                    "actual_bytes": size,
                    "expected_sha256": exp["sha256"].lower(),
                    "actual_sha256": sha,
                }
            )
        inventory_files.append(
            {"path": path, "id": file_id, "size": size, "sha256": sha}
        )

    missing_remote = sorted(set(expected) - seen_paths)
    extra_remote = sorted(seen_paths - set(expected))
    if (
        dup_paths
        or dup_ids
        or missing_sha
        or missing_remote
        or extra_remote
        or mismatched
    ):
        raise ValueError(
            json.dumps(
                {
                    "remote_subpath": subpath,
                    "duplicate_paths": dup_paths[:10],
                    "duplicate_ids": dup_ids[:10],
                    "missing_remote_sha256": missing_sha[:10],
                    "missing_remote_paths": missing_remote[:10],
                    "extra_remote_paths": extra_remote[:10],
                    "mismatched": mismatched[:10],
                }
            )
        )

    inventory_files.sort(key=lambda entry: entry["path"])
    result = {
        "remote_subpath": subpath,
        "file_count": len(inventory_files),
        "total_bytes": sum(entry["size"] for entry in inventory_files),
        "verified_sha256": True,
        "files": inventory_files,
    }
    if out_inventory is not None:
        out_inventory.parent.mkdir(parents=True, exist_ok=True)
        out_inventory.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return {k: v for k, v in result.items() if k != "files"}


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

    p_checksum = sub.add_parser("checksum")
    p_checksum.add_argument("sha256_file", type=Path)
    p_checksum.add_argument("remote_subpath")

    p_audit = sub.add_parser("audit")
    p_audit.add_argument("manifest_json", type=Path)
    p_audit.add_argument("remote_subpath")
    p_audit.add_argument("out_inventory", nargs="?", type=Path, default=None)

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
    elif args.action == "checksum":
        subprocess.run(checksum_cmd(args.sha256_file, args.remote_subpath), check=True)
    elif args.action == "audit":
        print(
            json.dumps(
                inventory_audit(
                    args.manifest_json, args.remote_subpath, args.out_inventory
                ),
                indent=2,
            )
        )
    else:
        spec = json.loads(args.spec_json.read_text(encoding="utf-8"))
        print(json.dumps(restore_check(spec), indent=2))
