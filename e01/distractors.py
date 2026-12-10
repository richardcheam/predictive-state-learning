"""Deterministic distractors: m independent cyclic sequences drawn from a finite library (protocol §2).

A library entry is (mode, symbols, n_phases). A distractor state is (entry index, phase); mode 'cyc' repeats the symbols
periodically, symbols[(phase + t) % L]; mode 'end' plays symbols once and then repeats the last symbol,
symbols[min(phase + t, L - 1)] (an eventually-constant sequence whose identity may stay ambiguous for a long time).
Distractors are an
observation overlay on far-row cells that are never visible in the relevant world (checked in tests), so they affect no
dynamics, outcome feature or utility. Prior: uniform over (entry, phase) pairs, independent across distractors.
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from fractions import Fraction

from minigrid.core.constants import COLOR_TO_IDX, OBJECT_TO_IDX

SYMBOL_COLOURS = ("purple", "grey", "green")  # alphabet size 3, drawn as 'ball' objects


def states(lib):
    return [(e, p) for e, (_, _, nph) in enumerate(lib) for p in range(nph)]


def symbol(lib, state, t):
    e, p = state
    mode, sy, _ = lib[e]
    return sy[(p + t) % len(sy)] if mode == "cyc" else sy[min(p + t, len(sy) - 1)]


def seq(lib, state, start, stop):
    return tuple(symbol(lib, state, t) for t in range(start, stop))


def overlay(image, symbols):
    """Return a copy of the egocentric image with distractor symbols drawn on far-row cells (x=i, y=0)."""
    out = image.copy()
    for i, s in enumerate(symbols):
        out[i, 0] = (OBJECT_TO_IDX["ball"], COLOR_TO_IDX[SYMBOL_COLOURS[s]], 0)
    return out


def predictability(lib, T):
    """Mean over t = 0..T of H(S_t | S_0..S_{t-1}) in bits (lower = more predictable); exact, per distractor.

    For a deterministic stream the chain rule gives sum_t H(S_t | past) = H(S_0..S_T), so this equals the entropy of the
    stream over its first T + 1 symbols divided by T + 1. It does not depend on when the stream becomes identifiable and it
    counts distinct pasts, whereas predictive information demand counts distinct futures (see terminal_classes).
    """
    st = states(lib)
    n = len(st)
    total = 0.0
    for t in range(T + 1):
        groups = defaultdict(Counter)
        for s in st:
            full = seq(lib, s, 0, t + 1)
            groups[full[:-1]][full[-1]] += 1
        h = 0.0
        for past, cnt in groups.items():
            tot = sum(cnt.values())
            hp = -sum((c / tot) * math.log2(c / tot) for c in cnt.values())
            h += (tot / n) * hp
        total += h
    return total / (T + 1)


def terminal_classes(lib, T, H):
    """(#predictive classes, max #classes among histories sharing the last symbol) for one distractor.

    A history is the symbol sequence S_0..S_T; its predictive class is the distribution of the next H symbols.
    """
    st = states(lib)
    by_hist = defaultdict(list)
    for s in st:
        by_hist[seq(lib, s, 0, T + 1)].append(seq(lib, s, T + 1, T + 1 + H))
    sig = {}
    for h, futs in by_hist.items():
        c = Counter(futs)
        n = len(futs)
        sig[h] = tuple(sorted((f, Fraction(k, n)) for f, k in c.items()))
    n_all = len(set(sig.values()))
    by_last = defaultdict(set)
    for h, sg in sig.items():
        by_last[h[-1]].add(sg)
    return n_all, max(len(v) for v in by_last.values()), sig


def continuation_classes(lib, T):
    """U_t for the distractor factor: number of distinct sets of feasible continuations S_{t+1..T}, t = 0..T."""
    st = states(lib)
    out = []
    for t in range(T + 1):
        fut = defaultdict(set)
        for s in st:
            fut[seq(lib, s, 0, t + 1)].add(seq(lib, s, t + 1, T + 1))
        out.append(len({frozenset(v) for v in fut.values()}))
    return out
