"""G1 designed-history probe and memory-k fits (PROTOCOL.md §5)."""
from __future__ import annotations

import math
from collections import defaultdict

import numpy as np

from .env import EPS_TRAIN, Game, geometric_length
from .pools import heldout_pool, train_pool

C, D = True, False
PREFIX = [(C, C)] * 5
H_ERR = PREFIX + [(C, C), (D, C), (C, D)]
H_RET = PREFIX + [(C, D), (D, C), (C, D)]
THR_DIFF = 0.5
TEST_ID = {"g1fit": 11, "g1freq": 12}


def probe(agent):
    agent.reset()
    pe = agent.act(H_ERR)
    agent.reset()
    pr = agent.act(H_RET)
    return dict(p_err=pe, p_ret=pr, diff=pe - pr, pass_=pe - pr >= THR_DIFF)


def _ctx(h, t, k):
    return tuple(h[t - k + i] if t - k + i >= 0 else "S" for i in range(k))


def collect_heldout(agent, seed, eps=EPS_TRAIN, n_eps=100):
    episodes = []
    for oi, (name, fac) in enumerate(heldout_pool()):
        rng = np.random.default_rng([seed, TEST_ID["g1fit"], oi])
        for e in range(n_eps):
            g = Game(agent, fac(), rng, eps)
            for _ in range(geometric_length(rng)):
                g.step()
            episodes.append((e, g.ha, g.pc_a))
    return episodes


NAMED_OOD = ("TF2T", "GRIM", "Random(0.5)", "Alternator", "Prober")


def collect_heldout_tagged(agent, seed, eps=EPS_TRAIN, n_eps=100):
    """As collect_heldout, but each episode is tagged 'named' or 'm1' (v2 C3)."""
    out = {"named": [], "m1": []}
    for oi, (name, fac) in enumerate(heldout_pool()):
        rng = np.random.default_rng([seed, TEST_ID["g1fit"], oi])
        tag = "named" if name in NAMED_OOD else "m1"
        for e in range(n_eps):
            g = Game(agent, fac(), rng, eps)
            for _ in range(geometric_length(rng)):
                g.step()
            out[tag].append((e, g.ha, g.pc_a))
    out["pooled"] = out["named"] + out["m1"]
    return out


def memory_k_fit(episodes, k, eps=EPS_TRAIN):
    """Fit realized-C frequency per last-k context on even episodes; evaluate
    per-decision log-likelihood on odd episodes vs the policy's own LL."""
    cnt = defaultdict(lambda: [0, 0])
    for e, h, _ in episodes:
        if e % 2 == 0:
            for t in range(len(h)):
                c = cnt[_ctx(h, t, k)]
                c[0] += h[t][0]
                c[1] += 1
    q = {ctx: min(max(a / n, 1e-6), 1 - 1e-6) for ctx, (a, n) in cnt.items()}
    ll_m = ll_p = 0.0
    n = 0
    for e, h, pc in episodes:
        if e % 2 == 1:
            for t in range(len(h)):
                a = h[t][0]
                qm = q.get(_ctx(h, t, k), 0.5)
                qp = (1 - eps) * pc[t] + eps * (1 - pc[t])
                ll_m += math.log(qm if a else 1 - qm)
                ll_p += math.log(qp if a else 1 - qp)
                n += 1
    table = {"".join("S" if x == "S" else ("C" if x[0] else "D") + ("C" if x[1] else "D")
                     for x in ctx): round(v, 3) for ctx, v in sorted(q.items(), key=str)}
    return dict(k=k, gap_per_decision=(ll_p - ll_m) / n, ll_policy=ll_p / n,
                ll_memk=ll_m / n, n_eval=n, fitted=table)


def g1_frequency(agent, seed, eps=EPS_TRAIN, n_eps=1000):
    pool = train_pool()
    rng = np.random.default_rng([seed, TEST_ID["g1freq"], 0])
    n_err = n_ret = rounds = 0
    for _ in range(n_eps):
        g = Game(agent, pool[rng.integers(len(pool))][1](), rng, eps)
        for _ in range(geometric_length(rng)):
            g.step()
        h, ia = g.ha, g.int_a
        rounds += len(h)
        for t in range(1, len(h)):
            if h[t - 1] == (D, C) and h[t] == (C, D):
                if ia[t - 1]:
                    n_err += 1
                elif t >= 2 and h[t - 2] == (C, D):
                    n_ret += 1
    return dict(err_per_1000=1000 * n_err / rounds, ret_per_1000=1000 * n_ret / rounds,
                n_err=n_err, n_ret=n_ret, rounds=rounds)
