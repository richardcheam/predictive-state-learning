import pytest
from e01 import round6


@pytest.mark.parametrize("bits,count", [(1, 256), (2, 65536)])
def test_round6_regression(bits, count):
    res, n_enc = round6.run(bits)
    assert n_enc == count
    for name in round6.WEIGHTS:
        exp = round6.EXPECTED[(bits, name)]
        r = res[name]
        assert (r["max_objective"], r["n_optimal"], r["d_min"], r["d_max"]) == exp, (bits, name)


def test_float_agrees_on_optimal_sets():
    """A floating-point implementation selects the same optimal set (spec M1 test)."""
    import itertools
    bits = 1
    k = 2 ** bits
    for name, w in round6.WEIGHTS.items():
        exact, fl = [], []
        for enc in itertools.product(range(k), repeat=8):
            accs = round6.query_accuracies(enc)
            exact.append(sum(a * b for a, b in zip(w, accs)))
            fl.append(sum(float(a) * float(b) for a, b in zip(w, accs)))
        me, mf = max(exact), max(fl)
        set_e = {i for i, v in enumerate(exact) if v == me}
        set_f = {i for i, v in enumerate(fl) if abs(v - mf) < 1e-12}
        assert set_e == set_f
