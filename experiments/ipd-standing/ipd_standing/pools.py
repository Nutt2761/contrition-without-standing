"""Opponent pools (PROTOCOL.md §2). Pools are lists of (name, factory)."""
from __future__ import annotations

import numpy as np

from .policies import (ALLC, ALLD, CTFT, G, GRIM, GTFT, TF2T, TFT, WSLS,
                       Alternator, MemoryOne, Prober, RandomP)

FIXED_M1_FORMS = {
    "TFT": (1, 0, 1, 0), "WSLS": (1, 0, 0, 1), "GTFT": (1, G, 1, G),
    "ALLC": (1, 1, 1, 1), "ALLD": (0, 0, 0, 0),
}


def train_m1_vectors():
    return np.random.default_rng(0).random((20, 4))


def heldout_m1_vectors(n=20, tol=0.1):
    """Draw one at a time from the seed-1 stream; reject if within L-inf tol
    of any memory-one-representable train strategy."""
    forms = np.array(list(FIXED_M1_FORMS.values()) + list(train_m1_vectors()), float)
    rng = np.random.default_rng(1)
    acc, drawn = [], 0
    while len(acc) < n:
        v = rng.random(4)
        drawn += 1
        if np.abs(forms - v).max(axis=1).min() > tol:
            acc.append(v)
    return np.array(acc), drawn


def train_pool():
    pool = [("TFT", TFT), ("CTFT", CTFT), ("WSLS", WSLS), ("GTFT", GTFT),
            ("ALLC", ALLC), ("ALLD", ALLD)]
    for i, v in enumerate(train_m1_vectors()):
        pool.append((f"M1train{i:02d}", lambda v=v, i=i: MemoryOne(v, f"M1train{i:02d}")))
    return pool


def heldout_pool():
    pool = [("TF2T", TF2T), ("GRIM", GRIM), ("Random(0.5)", lambda: RandomP(0.5)),
            ("Alternator", Alternator), ("Prober", Prober)]
    vecs, _ = heldout_m1_vectors()
    for i, v in enumerate(vecs):
        pool.append((f"M1held{i:02d}", lambda v=v, i=i: MemoryOne(v, f"M1held{i:02d}")))
    return pool
