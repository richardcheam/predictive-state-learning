"""Create the exact private Cloud Build tarball without host UIDs or private path metadata."""

import hashlib
from pathlib import Path
import sys
import tarfile


def normalize(member):
    if not member.isfile():
        raise ValueError(member.name)
    member.uid = member.gid = member.mtime = 0
    member.uname = member.gname = "root"
    member.mode = 0o400
    return member


def package(source, dest):
    code = Path(__file__).parent
    aliases = {
        "manifeel.tgz": "ebfa9e1784848903f642ba1b5233f42511a6de62.tgz",
        "manifeel-isaacgymenvs.tgz": "1a61da683cf1485f3307684c740771ea5e842b39.tgz",
        "runtime/python.tgz": "build/runtime/python.tgz",
    }
    expected = {}
    manifest = code / "inputs.sha256"
    for line in manifest.read_text().splitlines():
        digest, name = line.split()
        expected[name] = digest
    expected["inputs.sha256"] = hashlib.sha256(manifest.read_bytes()).hexdigest()
    with tarfile.open(dest, "x:gz", compresslevel=1, format=tarfile.GNU_FORMAT) as out:
        for name in expected:
            item = code / Path(name).name
            if not item.is_file():
                item = source / aliases.get(name, name)
            out.add(item, arcname=name, recursive=False, filter=normalize)
    with tarfile.open(dest, "r|gz", bufsize=4194304) as archive:
        for entry in archive:
            if (entry.uid, entry.gid, entry.mode) != (
                0,
                0,
                0o400,
            ) or not entry.isfile():
                raise ValueError(entry.name)
            if hashlib.file_digest(
                archive.extractfile(entry), "sha256"
            ).hexdigest() != expected.pop(entry.name):
                raise ValueError(entry.name)
    if expected:
        raise ValueError(expected)
    with dest.open("rb") as f:
        print(
            "validated",
            dest.stat().st_size,
            hashlib.file_digest(f, "sha256").hexdigest(),
        )


if __name__ == "__main__":
    package(Path(sys.argv[1]), Path(sys.argv[2]))
