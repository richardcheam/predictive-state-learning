"""Rehash the closed archive from disk before private GCP staging."""

from pathlib import Path
import hashlib, tarfile, sys
from inputs import select


def verify(base, archive):
    expected = select(base)
    sums = []
    for key, b in [
        (
            "cache/big_vision/paligemma_tokenizer.model",
            (base / "paligemma_tokenizer.model").read_bytes(),
        ),
        ("run.json", b'{"run_id":"psl-taco-vitasoy-01"}'),
    ]:
        expected[key] = [len(b), hashlib.sha256(b).hexdigest()]
    digest = hashlib.sha256()

    class Reader:
        def read(self, n):
            data = stream.read(n)
            digest.update(data)
            return data

    with archive.open("rb", buffering=8 << 20) as stream:
        r = Reader()
        with tarfile.open(fileobj=r, mode="r|", bufsize=4 << 20) as tar:
            done = False
            for m in tar:
                if not m.isfile() or done:
                    raise ValueError(m.name)
                src = tar.extractfile(m)
                if m.name == "SHA256SUMS":
                    if expected or src.read() != ("".join(sums)).encode():
                        raise ValueError("sums")
                    done = True
                    continue
                size, sha = expected.pop(m.name)
                h = hashlib.sha256()
                for b in iter(lambda: src.read(4 << 20), b""):
                    h.update(b)
                if m.size != size or sha != h.hexdigest():
                    raise ValueError(m.name)
                sums.append(f"{sha}  {m.name}\n")
            if not done:
                raise ValueError("incomplete")
        while r.read(1 << 20):
            pass
    return digest.hexdigest()


if __name__ == "__main__":
    print(verify(Path(sys.argv[1]), Path(sys.argv[2])))
