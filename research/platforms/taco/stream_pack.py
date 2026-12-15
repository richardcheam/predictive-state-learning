"""Bypass external staging media. Compare resulting MD5 with GCS before use."""

import sys, os, base64, hashlib, contextlib
from pathlib import Path
from pack import pack


class Pipe:
    def __init__(self):
        self.md5 = hashlib.md5()
        self.sha = hashlib.sha256()
        self.n = 0

    def open(self, *args, **kwargs):
        return contextlib.nullcontext(self)

    def write(self, data):
        self.md5.update(data)
        self.sha.update(data)
        self.n += len(data)
        return sys.__stdout__.buffer.write(data)


if __name__ == "__main__":
    base = Path(os.environ["B"])
    sink = Pipe()
    with contextlib.redirect_stdout(sys.stderr):
        stream = sys.__stdout__.buffer
        pack(base, sink)
        stream.flush()
    (base / "stream.hash").write_text(
        f"{sink.n} {base64.b64encode(sink.md5.digest()).decode()} {sink.sha.hexdigest()}\n"
    )
