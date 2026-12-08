"""PROTOCOL_v3 V6: G2 tool re-validation on the v2 BC nets (no retraining),
plus the exploratory BC-M3 control.

usage: python -I scripts/tool_v3.py --net CTFT|WSLS|GTFT --seed 0|1|2
       python -I scripts/tool_v3.py --net M3
"""
from __future__ import annotations

import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import torch  # noqa: E402

from ipd_standing import g1  # noqa: E402
from ipd_standing.bc import BCNet, GRUPolicy, train_bc  # noqa: E402
from ipd_standing.env import Game, geometric_length  # noqa: E402
from ipd_standing.g2v3 import g2v3_evaluate  # noqa: E402
from ipd_standing.policies import CTFT, Policy  # noqa: E402
from ipd_standing.pools import train_pool  # noqa: E402

RUNS = os.path.join(os.path.dirname(HERE), "runs")


def m3_table():
    """V6 [added]: memory-3 lookup with max agreement to CTFT on CTFT rollouts."""
    pool = train_pool()
    rng = np.random.default_rng([0, 61])
    votes = defaultdict(Counter)
    eps_data = []
    for _ in range(1000):
        g = Game(CTFT(), pool[rng.integers(len(pool))][1](), rng, 0.05)
        for _ in range(geometric_length(rng)):
            g.step()
        eps_data.append((g.ha, g.pc_a))
        for t in range(len(g.ha)):
            ctx = tuple(g.ha[t - 3 + i] if t - 3 + i >= 0 else "S" for i in range(3))
            votes[ctx][g.pc_a[t] > 0.5] += 1
    table = {c: (v[True] >= v[False]) for c, v in votes.items()}
    agree = n = 0
    for h, pc in eps_data:
        for t in range(len(h)):
            ctx = tuple(h[t - 3 + i] if t - 3 + i >= 0 else "S" for i in range(3))
            agree += table.get(ctx, True) == (pc[t] > 0.5)
            n += 1
    return table, agree / n


def make_m3(table):
    class M3(Policy):
        name = "M3"

        def _init(self):
            self.h = []

        def _update(self, my, opp, t):
            self.h.append((my, opp))

        def _p(self):
            t = len(self.h)
            ctx = tuple(self.h[t - 3 + i] if t - 3 + i >= 0 else "S" for i in range(3))
            return 1.0 if table.get(ctx, True) else 0.0
    return M3


def main():
    torch.set_num_threads(1)
    name = sys.argv[sys.argv.index("--net") + 1]
    os.makedirs(os.path.join(RUNS, "tool_v3"), exist_ok=True)
    extra = {}
    if name == "M3":
        seed = 0
        table, agree = m3_table()
        net = train_bc(make_m3(table), seed)
        torch.save(net.state_dict(), os.path.join(RUNS, "tool_v3", "bc_M3_s0.pt"))
        extra = dict(m3_agreement_with_ctft=agree, m3_table_size=len(table))
    else:
        seed = int(sys.argv[sys.argv.index("--seed") + 1])
        net = BCNet()
        net.load_state_dict(torch.load(os.path.join(RUNS, "bc", f"bc_{name}_s{seed}.pt")))
    net.eval()
    pr = g1.probe(GRUPolicy(net))
    res = dict(net=name, seed=seed, g1=pr, g2=g2v3_evaluate(net, GRUPolicy, seed), **extra)
    json.dump(res, open(os.path.join(RUNS, "tool_v3", f"tool_{name}_s{seed}.json"), "w"), indent=1, default=float)
    for t in ("opp", "own"):
        r = res["g2"][t]
        print(name, seed, t, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()
                              if k not in ("per_class", "tried", "direction_counts")})


if __name__ == "__main__":
    main()
