"""GATE0_v8 (analytic): does standing pay beyond memory-2?
Exact product Markov chains (reachable-state BFS), exhaustive 2^16 memory-2
policies, 256 Boerlijst q-strategies + CTFT as standing agents.

usage: python -I scripts/gate0_v8.py          -> results/gate0_v8.json
"""
from __future__ import annotations

import itertools
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from ipd_standing.policies import G, P, R, S, T, standing_update  # noqa: E402
from ipd_standing.pools import train_m1_vectors  # noqa: E402

EPS, DELTA = 0.05, 0.99
B = (True, False)
JOINT = [(True, True), (True, False), (False, True), (False, False)]  # CC CD DC DD (own, opp)
JI = {j: i for i, j in enumerate(JOINT)}
CC = (True, True)


def pay(m, o):
    return (R if o else S) if m else (T if o else P)


# ------------------------------------------------------------------ FSMs
# FSM = (fresh_init, p(state)->P(C), trans(state, my, opp)->state), own perspective.
def m1(vec):
    return ("start", (lambda s: vec[0] if s == "start" else vec[JI[s]]), (lambda s, m, o: (m, o)))


TAG = {}


def _tag(last, good):
    return "C" if last else ("Dg" if good else "Db")


QORDER = [("C", "C"), ("C", "Dg"), ("C", "Db"), ("Dg", "C"), ("Dg", "Db"), ("Db", "C"), ("Db", "Dg"), ("Db", "Db")]
QI = {s: i for i, s in enumerate(QORDER)}


def qstrat(q):
    def p(s):
        me, op, lm, lo = s
        return float(q[QI[(_tag(lm, me), _tag(lo, op))]])

    def tr(s, m, o):
        me, op, _, _ = s
        me2, op2 = standing_update(me, op, m, o)
        return (me2, op2, m, o)
    return ((True, True, True, True), p, tr)


def ctft():
    return ((True, True), (lambda s: 0.0 if (s[0] and not s[1]) else 1.0), (lambda s, m, o: standing_update(s[0], s[1], m, o)))


def remorse():
    def p(s):
        me, op, lm, lo = s
        return 1.0 if (lm and lo) or not me else 0.0
    return ((True, True, True, True), p, lambda s, m, o: standing_update(s[0], s[1], m, o) + (m, o))


def ppavlov():
    def act(prev, tag):
        return prev == CC or (prev == (False, False) and tag == "special")

    def p(s):
        return 1.0 if act(*s) else 0.0

    def tr(s, m, o):
        prev, tag = s
        prescribed = act(prev, tag)
        if not m:
            tag = "special" if (prev == (False, False) or prescribed) else "normal"
        else:
            tag = None
        return ((m, o), tag)
    return ((CC, None), p, tr)


def prober():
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
    return ((0, True, True), p, tr)


def rstar():
    # state (own n-1, own n-2, opp n-1); D iff own n-1 = C, opp n-1 = D, own n-2 = C
    return ((True, True, True), (lambda s: 0.0 if (s[0] and not s[2] and s[1]) else 1.0), (lambda s, m, o: (m, s[0], o)))


NAMED = {
    "TFT": lambda: (True, (lambda s: 1.0 if s else 0.0), (lambda s, m, o: o)),
    "CTFT": ctft,
    "WSLS": lambda: (CC, (lambda s: 1.0 if s[0] == s[1] else 0.0), (lambda s, m, o: (m, o))),
    "GTFT": lambda: (True, (lambda s: 1.0 if s else G), (lambda s, m, o: o)),
    "TF2T": lambda: ((True, True), (lambda s: 0.0 if (not s[0] and not s[1]) else 1.0), (lambda s, m, o: (o, s[0]))),
    "GRIM": lambda: (False, (lambda s: 0.0 if s else 1.0), (lambda s, m, o: s or (not o))),
    "Prober": prober,
    "ALLC": lambda: (0, (lambda s: 1.0), (lambda s, m, o: 0)),
    "ALLD": lambda: (0, (lambda s: 0.0), (lambda s, m, o: 0)),
    "Remorse": remorse,
    "PrudentPavlov": ppavlov,
}


def warm(f):
    init, p, tr = f
    s = init
    for _ in range(10):
        s = tr(s, True, True)
    return s


# ------------------------------------------------------------------ chains
def chain(agent, opp, extra=None):
    """Reachable product chain for fixed agent FSM vs opponent FSM, starting
    after the 10-CC warm-up. Returns (T, r, coop_opp, x0)."""
    (ia, pa, ta), (io, po, to) = agent, opp
    x0 = (warm(agent), warm(opp))
    idx = {x0: 0}
    order = [x0]
    rows = []
    k = 0
    while k < len(order):
        sa, so = order[k]
        qa = pa(sa) * (1 - EPS) + (1 - pa(sa)) * EPS
        qo = po(so) * (1 - EPS) + (1 - po(so)) * EPS
        row = []
        for m, o in JOINT:
            pr = (qa if m else 1 - qa) * (qo if o else 1 - qo)
            nx = (ta(sa, m, o), to(so, o, m))
            if nx not in idx:
                idx[nx] = len(order)
                order.append(nx)
            row.append((idx[nx], pr, pay(m, o), o))
        rows.append(row)
        k += 1
    n = len(order)
    Tm = np.zeros((n, n))
    r = np.zeros(n)
    c = np.zeros(n)
    for i, row in enumerate(rows):
        for j, pr, rew, o in row:
            Tm[i, j] += pr
            r[i] += pr * rew
            c[i] += pr * o
    return Tm, r, c


def value(Tm, vec):
    z = np.linalg.solve(np.eye(len(vec)) - DELTA * Tm, vec)
    return (1 - DELTA) * z[0]


def V(agent, opp):
    Tm, r, c = chain(agent, opp)
    return value(Tm, r), value(Tm, c)


def m2_chain(opp):
    """Product chain (last-2 joint actions, opponent state) with per-state
    rows for agent-intends-C and agent-intends-D."""
    io, po, to = opp
    x0 = ((0, 0), warm(opp))
    idx = {x0: 0}
    order = [x0]
    rows = []
    k = 0
    while k < len(order):
        (j2, j1), so = order[k]
        qo = po(so) * (1 - EPS) + (1 - po(so)) * EPS
        per = []
        for intend in (True, False):
            qa = (1 - EPS) if intend else EPS
            row = []
            for m, o in JOINT:
                pr = (qa if m else 1 - qa) * (qo if o else 1 - qo)
                nx = ((j1, JI[(m, o)]), to(so, o, m))
                if nx not in idx:
                    idx[nx] = len(order)
                    order.append(nx)
                row.append((idx[nx], pr, pay(m, o)))
            per.append(row)
        rows.append(((4 * j2 + j1), per))
        k += 1
    n = len(order)
    TC, TD = np.zeros((n, n)), np.zeros((n, n))
    rC, rD = np.zeros(n), np.zeros(n)
    aidx = np.zeros(n, int)
    for i, (ai, (rowC, rowD)) in enumerate(rows):
        aidx[i] = ai
        for j, pr, rew in rowC:
            TC[i, j] += pr
            rC[i] += pr * rew
        for j, pr, rew in rowD:
            TD[i, j] += pr
            rD[i] += pr * rew
    return TC, TD, rC, rD, aidx


ALL_BITS = ((np.arange(65536)[:, None] >> np.arange(16)[None, :]) & 1).astype(bool)  # bit j -> C


def best_m2(opp, chunk=4096):
    TC, TD, rC, rD, aidx = m2_chain(opp)
    n = len(rC)
    best, arg = -1e9, -1
    I = np.eye(n)
    for s0 in range(0, 65536, chunk):
        bits = ALL_BITS[s0:s0 + chunk][:, aidx]  # (b, n) True -> C
        M = np.where(bits[:, :, None], TC[None], TD[None])
        rv = np.where(bits, rC[None], rD[None])
        z = np.linalg.solve(I[None] - DELTA * M, rv[:, :, None])[:, 0, 0]
        v = (1 - DELTA) * z
        i = int(np.argmax(v))
        if v[i] > best:
            best, arg = float(v[i]), s0 + i
    return best, arg


def m2_policy_fsm(policy):
    bits = [(policy >> j) & 1 for j in range(16)]
    return ((0, 0), (lambda s: float(bits[4 * s[0] + s[1]])), (lambda s, m, o: (s[1], JI[(m, o)])))


# ------------------------------------------------------------------ opponents
def opponent_space():
    ops = []
    for v in itertools.product((1, 0), repeat=4):
        ops.append(("i", "M1det" + "".join("C" if x else "D" for x in v), ("m1", tuple(float(x) for x in v))))
    for q in itertools.product((1, 0), repeat=8):
        ops.append(("ii", "q" + "".join(str(x) for x in q), ("q", q)))
    for nme in NAMED:
        ops.append(("iii", nme, ("named", nme)))
    return ops


def c2_opponents():
    ops = [("c2", n, ("named", n)) for n in ("TFT", "CTFT", "WSLS", "GTFT", "ALLC", "ALLD")]
    for i, v in enumerate(train_m1_vectors()):
        ops.append(("c2", f"M1train{i:02d}", ("m1", tuple(float(x) for x in v))))
    w = {"TFT": 0.175, "CTFT": 0.175, "WSLS": 0.175, "GTFT": 0.175, "ALLD": 0.10, "ALLC": 0.05}
    w.update({f"M1train{i:02d}": 0.0075 for i in range(20)})
    return ops, w


def build(spec):
    kind, arg = spec
    if kind == "m1":
        return m1(arg)
    if kind == "q":
        return qstrat(arg)
    return NAMED[arg]()


S_AGENTS = [("CTFT", ("named", "CTFT"))] + [("q" + "".join(str(x) for x in q), ("q", q)) for q in itertools.product((1, 0), repeat=8)]


def evaluate(item):
    fam, name, spec = item
    o = build(spec)
    bm2, pol = best_m2(o)
    bestS, argS = -1e9, None
    for sname, sspec in S_AGENTS:
        v, _ = V(build(sspec), o)
        if v > bestS:
            bestS, argS = v, sname
    v_ctft, coop_ctft = V(ctft(), o)
    v_rstar, _ = V(rstar(), o)
    return dict(family=fam, name=name, spec=[spec[0], list(spec[1]) if not isinstance(spec[1], str) else spec[1]],
                best_M2=bm2, best_M2_policy=format(pol, "016b")[::-1], best_S=bestS, best_S_strategy=argS,
                delta=bestS - bm2, V_CTFT=v_ctft, V_RSTAR=v_rstar, coop_vs_CTFT=coop_ctft)


def main():
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    c2ops, w = c2_opponents()
    # regression check
    regr = {}
    for nm, f in (("CTFT", ctft), ("RSTAR", rstar)):
        regr[nm] = sum(w[n] * V(f(), build(sp))[0] for _, n, sp in c2ops)
    print("regression:", {k: round(v, 5) for k, v in regr.items()}, "targets CTFT 2.4469 RSTAR 2.4428")
    regr = {k: float(v) for k, v in regr.items()}
    ok = bool(abs(regr["CTFT"] - 2.4469) <= 1e-3 and abs(regr["RSTAR"] - 2.4428) <= 1e-3)
    out = dict(regression=regr, regression_pass=ok)
    if not ok:
        json.dump(out, open(os.path.join(os.path.dirname(HERE), "results", "gate0_v8.json"), "w"), indent=1, default=float)
        raise SystemExit("regression check FAILED; stop")
    items = opponent_space() + c2ops
    with Pool(int(os.environ.get("NPROC", "9"))) as p:
        res = p.map(evaluate, items, chunksize=4)
    out["opponents"] = res
    json.dump(out, open(os.path.join(os.path.dirname(HERE), "results", "gate0_v8.json"), "w"), indent=1, default=float)
    print("evaluated", len(res))


if __name__ == "__main__":
    main()
