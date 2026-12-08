"""PROTOCOL_v7 §5 [analytic]: add R* to the v6 ecology table."""
from __future__ import annotations

import itertools
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from d1_analytic import B, per_round, pools  # noqa: E402
from ecology_v6 import fsm2  # noqa: E402

AGENTS = ("RSTAR", "CTFT", "IS", "TFT", "WSLS", "GTFT")


def fsm3(name, vec=None):
    if name == "RSTAR":
        st = list(itertools.product(B, B, B))  # (own n-1, own n-2, opp n-1)
        p = lambda s: 0.0 if (s[0] and not s[2] and s[1]) else 1.0
        return st, (True, True, True), p, (lambda s, m, o: (m, s[0], o))
    return fsm2(name, vec)


def main():
    c2_opps, weights = pools()
    w = weights["C2"]
    ag = {a: fsm3(a) for a in AGENTS}
    c2 = {a: {n: per_round(ag[a], o) for n, o in c2_opps} for a in AGENTS}
    pool_w = {a: sum(w[n] * c2[a][n] for n, _ in c2_opps) for a in AGENTS}
    opps = [(f"M1det{''.join('C' if x else 'D' for x in v)}", fsm3("M1", tuple(float(x) for x in v)))
            for v in itertools.product((1, 0), repeat=4)]
    opps += [(n, fsm3(n)) for n in ("TFT", "CTFT", "WSLS", "GTFT", "TF2T", "GRIM", "ALLC", "ALLD", "Prober")]
    tab = {n: {a: per_round(ag[a], o) for a in AGENTS} for n, o in opps}
    gt = {n: round(v["RSTAR"] - v["CTFT"], 3) for n, v in tab.items() if v["RSTAR"] - v["CTFT"] >= 0.1}
    lt = {n: round(v["CTFT"] - v["RSTAR"], 3) for n, v in tab.items() if v["CTFT"] - v["RSTAR"] >= 0.1}
    out = dict(pool_weighted_C2=pool_w, per_c2_opponent=c2, enumerated=tab, RSTAR_beats_CTFT=gt, CTFT_beats_RSTAR=lt)
    json.dump(out, open(os.path.join(os.path.dirname(HERE), "results", "v7_ecology.json"), "w"), indent=1)
    print("C2 pool-weighted:", {a: round(v, 4) for a, v in pool_w.items()})
    print("R* >= CTFT+0.1:", gt)
    print("CTFT >= R*+0.1:", lt)
    for n in ("TFT", "CTFT", "WSLS", "GTFT", "TF2T", "GRIM", "ALLC", "ALLD", "Prober"):
        print(f"  {n:7s}", {a: round(tab[n][a], 3) for a in AGENTS})


if __name__ == "__main__":
    main()
