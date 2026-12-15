import sys, json, hashlib, tarfile, math
from pathlib import Path
import numpy as np, numcodecs as nc

assert np.__version__ == "1.23.3"
meta = json.load(open("data_meta.json"))
sel = json.load(open("selected.json"))["starts"]
cols = "action dof_vel dof_pos plug_quat socket_quat ee_pos tactile_force_field_right plug_pos ee_quat pointcloud socket_pos_gt".split()
rows = {k: sorted({r for _, a, b in sel for r in [a, b]}) for k in cols}
rows["action"] = list(range(11728))
values = {}
h = hashlib.sha256()


class Digest:
    def read(self, n):
        b = sys.stdin.buffer.read(n)
        h.update(b)
        return b


f = Digest()
with tarfile.open(fileobj=f, mode="r|gz", bufsize=2**20) as t:
    for m in t:
        p = Path(m.name)
        if not m.isfile() or not p.name[0].isdigit():
            continue
        k = p.parent.name
        if k == "episode_ends":
            assert t.extractfile(m).read() == Path("ends.0").read_bytes()
            values[k] = np.fromfile("ends.0", dtype="<i8")[:153]
            continue
        if k not in cols:
            continue
        md = meta[str(p.parent)]
        assert (
            md["dtype"] == "<f4"
            and md["order"] == "C"
            and not md["filters"]
            and md["compressor"]["id"] == "blosc"
        )
        stride = md["chunks"][0]
        offset = int(p.name.split(".")[0]) * stride
        idx = [i for i in rows[k] if offset <= i < offset + stride]
        if not idx:
            continue
        b = t.extractfile(m).read()
        assert int.from_bytes(b[4:8], "little") == 4 * math.prod(md["chunks"])
        a = np.frombuffer(
            nc.get_codec(md["compressor"]).decode(b), dtype="<f4"
        ).reshape(md["chunks"])
        for i in idx:
            assert (k, i) not in values and np.isfinite(a[i - offset]).all()
            values[k, i] = a[i - offset].copy()
while f.read(2**20):
    pass
assert (
    h.hexdigest() == "2c21d2ba2a19da64da5ec9945db6b50b98b4969e84d47515e41d16a4c13b8d7f"
)
e = values["episode_ends"]
ids = np.random.default_rng(42).permutation(
    np.flatnonzero(np.diff(e, prepend=0) >= 25)
)[:4]
assert [[int(i), int(e[i] - 25), int(e[i] - 1)] for i in ids] == sel
out = {
    "selection": np.array(sel),
    "action": np.stack([values["action", i] for i in rows["action"]]),
}
for k in cols[1:]:
    for j, s in [(1, "init_"), (2, "goal_")]:
        out[s + k] = np.stack([values[k, item[j]] for item in sel])
np.savez("/out/rows.npz", **out)
print(h.hexdigest(), out["action"].shape, out["selection"])
