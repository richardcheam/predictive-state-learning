"""One private streaming archive. Verify each member before packing."""

import hashlib, io, os, tarfile, tempfile, shutil
from pathlib import Path
from acquire import acquire, select


def pack(base, out):
    entries = select(base)
    sums = []
    with tempfile.TemporaryDirectory() as folder, out.open(
        "xb", buffering=16 << 20
    ) as f, tarfile.open(fileobj=f, mode="w|", bufsize=4 << 20) as tar:

        def add(key, stream, size, digest):
            info = tarfile.TarInfo(key)
            info.size = size
            tar.addfile(info, stream)
            sums.append(f"{digest}  {key}\n")

        def member(k, path):
            with path.open("rb") as src:
                add(k, src, *entries[k])
            path.unlink()

        if shutil.disk_usage(folder).free < (3 << 30):
            raise RuntimeError("scratch space")
        acquire(base, Path(folder), member)
        for k, b in [
            (
                "cache/big_vision/paligemma_tokenizer.model",
                (base / "paligemma_tokenizer.model").read_bytes(),
            ),
            ("run.json", b'{"run_id":"psl-taco-vitasoy-01"}'),
        ]:
            add(k, io.BytesIO(b), len(b), hashlib.sha256(b).hexdigest())
        b = "".join(sums).encode()
        add("SHA256SUMS", io.BytesIO(b), len(b), "")


if __name__ == "__main__":
    pack(Path(os.environ["B"]), Path(os.environ["R"]) / "verified.tar")
