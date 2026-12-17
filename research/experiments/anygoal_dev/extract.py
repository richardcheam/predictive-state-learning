import requests, h5py, io


class Remote(io.RawIOBase):
    def __init__(self, v):
        url = (
            "https://huggingface.co/datasets/HazelNam/anygoal/resolve/1719e7dab2fbeb07a0d5c3cf9cd881bc49510c88/"
            + v
            + "_test.h5"
        )
        self.s = requests.Session()
        self.url = url
        self.i = 0
        self.n = int(self.get(0, 7).headers["Content-Range"].split("/")[-1])

    def get(self, a, b):
        r = self.s.get(self.url, headers={"Range": f"bytes={a}-{b}"}, timeout=30)
        assert r.status_code == 206 and len(r.content) == b - a + 1, (
            r.status_code,
            len(r.content),
        )
        return r

    def seek(self, o, w=0):
        self.i = [0, self.i, self.n][w] + o
        return self.i

    def tell(self):
        return self.i

    def readinto(self, b):
        i = self.i
        self.i += len(b)
        b[:] = self.get(i, self.i - 1).content
        return len(b)


import numpy as np, json, hashlib


def digest(a):
    return hashlib.sha256(a.tobytes()).hexdigest()


if __name__ == "__main__":
    result = {"numpy": np.__version__}
    for v, seed in zip(
        ["stackt", "pusht_antigoal"], np.random.SeedSequence(42).spawn(2)
    ):
        with h5py.File(Remote(v), "r") as f:
            lengths = f["ep_len"][:].flatten()
            offsets = f["ep_offset"][:].flatten()
            print(
                v, len(lengths), len(offsets), f["state"], f["state"].chunks, flush=True
            )
            rng = np.random.Generator(np.random.PCG64(seed))
            ids = rng.permutation(np.flatnonzero(lengths >= 26))
            assert len(ids) >= 30
            rows = []
            result[v] = dict(
                reserve_hash=digest(ids[6:30]),
                length_hash=digest(lengths),
                offset_hash=digest(offsets),
                before=rng.bit_generator.state,
                rows=rows,
            )
            for i in ids[:6]:
                t = int(rng.integers(lengths[i] - 25))
                j = int(offsets[i]) + t
                assert (
                    int(f["episode_idx"][j].item()) == i
                    and int(f["step_idx"][j].item()) == t
                )
                rows.append(
                    dict(
                        id=int(i),
                        start=t,
                        index=j,
                        states=f["state"][[j, j + 25]].tolist(),
                    )
                )
            result[v]["after"] = rng.bit_generator.state
            print(v, "ok", flush=True)
    with open("/tmp/agd15/dev.json", "x") as out:
        json.dump(result, out, sort_keys=True)
