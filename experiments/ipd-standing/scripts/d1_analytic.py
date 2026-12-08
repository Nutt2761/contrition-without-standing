"""D1 (PROTOCOL_v3 V3): exact expected per-round reward of fixed strategies
against the v2 pool and the C2 pool, eps=0.05, delta=0.99, via the product
Markov chain on realized actions; (1-delta) * sum_t delta^t E[r_t], t<5000."""
from __future__ import annotations

import itertools
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from ipd_standing.policies import G, P, R, S, T, standing_update  # noqa: E402
from ipd_standing.pools import train_m1_vectors  # noqa: E402

EPS, DELTA, TMAX = 0.05, 0.99, 5000
B = (True, False)
OUTC = [(True, True), (True, False), (False, True), (False, False)]


def fsm(name, vec=None):
    """Return (states, init, p(state), trans(state, my, opp))."""
    if name == "ALLD":
        return [0], 0, lambda s: 0.0, lambda s, m, o: 0
    if name == "ALLC":
        return [0], 0, lambda s: 1.0, lambda s, m, o: 0
    if name in ("TFT", "GTFT"):
        g = 0.0 if name == "TFT" else G
        return list(B), True, (lambda s: 1.0 if s else g), (lambda s, m, o: o)
    if name == "WSLS":
        return OUTC, (True, True), (lambda s: 1.0 if s[0] == s[1] else 0.0), (lambda s, m, o: (m, o))
    if name == "CTFT":
        st = list(itertools.product(B, B))
        return st, (True, True), (lambda s: 0.0 if (s[0] and not s[1]) else 1.0), \
            (lambda s, m, o: standing_update(s[0], s[1], m, o))
    if name == "M1":
        st = ["start"] + OUTC
        return st, "start", (lambda s: vec[0] if s == "start" else vec[OUTC.index(s)]), (lambda s, m, o: (m, o))
    raise ValueError(name)


def pay(m, o):
    return (R if o else S) if m else (T if o else P)


def per_round(a, o):
    sa, ia, pa, ta = a
    so, io, po, to = o
    states = list(itertools.product(sa, so))
    idx = {s: i for i, s in enumerate(states)}
    n = len(states)
    M = np.zeros((n, n))
    r = np.zeros(n)
    for (x, y), i in idx.items():
        qa = pa(x) * (1 - EPS) + (1 - pa(x)) * EPS
        qo = po(y) * (1 - EPS) + (1 - po(y)) * EPS
        for m, ob in OUTC:
            pr = (qa if m else 1 - qa) * (qo if ob else 1 - qo)
            r[i] += pr * pay(m, ob)
            M[idx[(ta(x, m, ob), to(y, ob, m))], i] += pr
    mu = np.zeros(n)
    mu[idx[(ia, io)]] = 1.0
    tot, w = 0.0, 1.0
    for _ in range(TMAX):
        tot += w * (r @ mu)
        mu = M @ mu
        w *= DELTA
    return (1 - DELTA) * tot


def pools():
    vecs = train_m1_vectors()
    opps = [("TFT", fsm("TFT")), ("CTFT", fsm("CTFT")), ("WSLS", fsm("WSLS")), ("GTFT", fsm("GTFT")),
            ("ALLC", fsm("ALLC")), ("ALLD", fsm("ALLD"))]
    opps += [(f"M1train{i:02d}", fsm("M1", v)) for i, v in enumerate(vecs)]
    w_v2 = {n: 1 / len(opps) for n, _ in opps}
    w_c2 = {n: 0.175 for n in ("TFT", "CTFT", "WSLS", "GTFT")}
    w_c2.update({"ALLD": 0.10, "ALLC": 0.05})
    w_c2.update({f"M1train{i:02d}": 0.0075 for i in range(20)})
    return opps, {"v2": w_v2, "C2": w_c2}


def main():
    opps, weights = pools()
    agents = {n: fsm(n) for n in ("ALLD", "ALLC", "TFT", "CTFT", "WSLS", "GTFT")}
    table = {a: {n: per_round(agents[a], o) for n, o in opps} for a in agents}
    oracle_set = ("ALLD", "ALLC", "TFT", "CTFT", "WSLS")
    oracle = {n: max(table[a][n] for a in oracle_set) for n, _ in opps}
    oracle_choice = {n: max(oracle_set, key=lambda a: table[a][n]) for n, _ in opps}
    out = {"per_opponent": table, "oracle": oracle, "oracle_choice": oracle_choice, "pools": {}}
    for pname, w in weights.items():
        assert abs(sum(w.values()) - 1) < 1e-9
        row = {a: sum(w[n] * table[a][n] for n, _ in opps) for a in ("ALLD", "TFT", "CTFT", "WSLS", "GTFT")}
        row["oracle"] = sum(w[n] * oracle[n] for n, _ in opps)
        row["oracle_minus_ALLD"] = row["oracle"] - row["ALLD"]
        out["pools"][pname] = row
        print(pname, {k: round(v, 4) for k, v in row.items()})
    print("per-opponent best response:", oracle_choice)
    print("vs TFT:", {a: round(table[a]["TFT"], 4) for a in agents}, "vs ALLD:", {a: round(table[a]["ALLD"], 4) for a in agents})
    os.makedirs(os.path.join(os.path.dirname(HERE), "results"), exist_ok=True)
    json.dump(out, open(os.path.join(os.path.dirname(HERE), "results", "d1_analytic.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
