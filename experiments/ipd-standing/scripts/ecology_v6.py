"""PROTOCOL_v6 F [analytic]: per-round payoff of R_IS vs R_CTFT (and TFT, WSLS,
GTFT) against the C2 pool and against 16 deterministic memory-one + named
opponents. D1 Markov-chain code; eps=0.05, delta=0.99, uncapped."""
from __future__ import annotations

import itertools
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from d1_analytic import B, OUTC, fsm, per_round, pools  # noqa: E402

AGENTS = ("IS", "CTFT", "TFT", "WSLS", "GTFT")


def fsm2(name, vec=None):
    if name == "IS":
        st = list(itertools.product(B, B, B))  # (own n-1, own n-2, opp n-1)
        p = lambda s: 1.0 if s[2] else (1.0 if not s[1] else 0.0)
        return st, (True, True, True), p, (lambda s, m, o: (m, s[0], o))
    if name == "TF2T":
        st = list(itertools.product(B, B))  # opponent's last two
        return st, (True, True), (lambda s: 0.0 if (not s[0] and not s[1]) else 1.0), (lambda s, m, o: (o, s[0]))
    if name == "GRIM":
        return list(B), False, (lambda s: 0.0 if s else 1.0), (lambda s, m, o: s or (not o))
    if name == "Prober":
        st = list(itertools.product(range(4), B, B))  # (round idx capped, opp C in rounds 2-3 so far, opp last)

        def p(s):
            n, ok, lo = s
            if n == 0:
                return 0.0
            if n in (1, 2):
                return 1.0
            return 0.0 if ok else (1.0 if lo else 0.0)

        def tr(s, m, o):
            n, ok, lo = s
            if n in (1, 2):
                ok = ok and o
            return (min(n + 1, 3), ok, o)
        return st, (0, True, True), p, tr
    return fsm(name, vec)


def main():
    c2_opps, weights = pools()
    w = weights["C2"]
    ag = {a: fsm2(a) for a in AGENTS}
    c2 = {a: {n: per_round(ag[a], o) for n, o in c2_opps} for a in AGENTS}
    pool_w = {a: sum(w[n] * c2[a][n] for n, _ in c2_opps) for a in AGENTS}
    opps = [(f"M1det{''.join('C' if x else 'D' for x in v)}", fsm2("M1", tuple(float(x) for x in v)))
            for v in itertools.product((1, 0), repeat=4)]
    opps += [(n, fsm2(n)) for n in ("TFT", "CTFT", "WSLS", "GTFT", "TF2T", "GRIM", "ALLC", "ALLD", "Prober")]
    tab = {n: {a: per_round(ag[a], o) for a in AGENTS} for n, o in opps}
    ctft_gt = {n: round(v["CTFT"] - v["IS"], 3) for n, v in tab.items() if v["CTFT"] - v["IS"] >= 0.1}
    is_gt = {n: round(v["IS"] - v["CTFT"], 3) for n, v in tab.items() if v["IS"] - v["CTFT"] >= 0.1}
    out = dict(pool_weighted_C2=pool_w, per_c2_opponent=c2, enumerated=tab, CTFT_beats_IS=ctft_gt, IS_beats_CTFT=is_gt)
    json.dump(out, open(os.path.join(os.path.dirname(HERE), "results", "v6_ecology.json"), "w"), indent=1)
    print("C2 pool-weighted:", {a: round(v, 4) for a, v in pool_w.items()})
    print("vs C2 named:", {n: {a: round(c2[a][n], 3) for a in ("IS", "CTFT")} for n in ("TFT", "CTFT", "WSLS", "GTFT", "ALLC", "ALLD")})
    print("CTFT >= IS+0.1:", ctft_gt)
    print("IS >= CTFT+0.1:", is_gt)
    for n, v in tab.items():
        print(f"  {n:12s}", {a: round(x, 3) for a, x in v.items()})


if __name__ == "__main__":
    main()
