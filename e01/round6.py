"""Round 6 finite-state diagnostic (reconstruction; spec: research/experiments/E01/round6_diagnostic_spec.md).

Exact rational arithmetic throughout. Enumerates every deterministic encoder from the
8 equally likely states of (x, y, n) to 2**B codes, with an optimal per-query decoder,
and reports downstream accuracy over the set of optimal encoders for each weight vector.
"""
from fractions import Fraction as F
import itertools

STATES = list(itertools.product([0, 1], repeat=3))  # (x, y, n)
QUERIES = [lambda s: s[2], lambda s: s[0], lambda s: s[1], lambda s: s[0] ^ s[1]]  # n, x, y, x xor y
WEIGHTS = {
    "frequency": [F(70, 100), F(25, 100), F(4, 100), F(1, 100)],
    "uniform": [F(1, 4)] * 4,
    "oracle": [F(0), F(1, 3), F(1, 3), F(1, 3)],
}


def query_accuracies(enc):
    """Exact accuracy of the optimal decoder for each query given encoder enc (len 8, code per state)."""
    accs = []
    for q in QUERIES:
        total = 0
        for code in set(enc):
            vals = [q(s) for s, e in zip(STATES, enc) if e == code]
            total += max(vals.count(0), vals.count(1))
        accs.append(F(total, 8))
    return accs


def run(bits):
    """Return {objective: dict(max_objective, n_optimal, d_min, d_max)} and the encoder count."""
    k = 2 ** bits
    best = {name: None for name in WEIGHTS}
    n_enc = 0
    for enc in itertools.product(range(k), repeat=8):
        n_enc += 1
        accs = query_accuracies(enc)
        d = sum(accs[1:]) / 3
        for name, w in WEIGHTS.items():
            j = sum(a * b for a, b in zip(w, accs))
            cur = best[name]
            if cur is None or j > cur["max_objective"]:
                best[name] = {"max_objective": j, "n_optimal": 1, "d_min": d, "d_max": d}
            elif j == cur["max_objective"]:
                cur["n_optimal"] += 1
                cur["d_min"] = min(cur["d_min"], d)
                cur["d_max"] = max(cur["d_max"], d)
    return best, n_enc


# Regression values from research/experiments/E01/round6_diagnostic_spec.md
EXPECTED = {
    (1, "frequency"): (F(17, 20), 2, F(1, 2), F(1, 2)),
    (1, "uniform"): (F(11, 16), 96, F(5, 8), F(3, 4)),
    (1, "oracle"): (F(3, 4), 8, F(3, 4), F(3, 4)),
    (2, "frequency"): (F(39, 40), 24, F(2, 3), F(2, 3)),
    (2, "uniform"): (F(7, 8), 24, F(1), F(1)),
    (2, "oracle"): (F(1), 24, F(1), F(1)),
}
