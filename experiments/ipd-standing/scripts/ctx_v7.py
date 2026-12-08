"""PROTOCOL_v7 §4: context batteries (CTFT, WSLS, GTFT natural warm-up to 10 CC;
ALLD: 10 natural rounds) followed by all 340 suffixes.

usage: python -I scripts/ctx_v7.py --seed S   -> runs/v7/ctx_sS.json
"""
from __future__ import annotations

import itertools
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import torch  # noqa: E402

from battery_v6 import OUTC, key, onehot_seq  # noqa: E402
from ipd_standing import v5  # noqa: E402
from ipd_standing.bc import GRUPolicy, seq_inputs  # noqa: E402
from ipd_standing.env import Game  # noqa: E402
from ipd_standing.policies import ALLD, CTFT, GTFT, WSLS  # noqa: E402
from pipeline_v5 import load  # noqa: E402

CTX = {"CTFT": (1, CTFT), "WSLS": (2, WSLS), "GTFT": (3, GTFT), "ALLD": (4, ALLD)}
OUT = os.path.join(os.path.dirname(HERE), "runs", "v7")


def ctx_battery(net, seed, name, n=100):
    cid, cls = CTX[name]
    suffixes = {L: list(itertools.product(OUTC, repeat=L)) for L in (1, 2, 3, 4)}
    P = {key(s): [] for L in suffixes for s in suffixes[L]}
    done = 0
    for j in range(n):
        rng = np.random.default_rng([seed, 221, cid, j])
        g = Game(GRUPolicy(net), cls(), rng, 0.0)
        if name == "ALLD":
            for _ in range(10):
                g.step()
        elif v5.natural_warmup(g) is None:
            continue
        done += 1
        with torch.no_grad():
            h_pre = net.hidden_seq(torch.from_numpy(seq_inputs(g.ha))[None])[0, -1]
            for L, sl in suffixes.items():
                X = torch.from_numpy(np.stack([onehot_seq(s) for s in sl]))
                out, _ = net.gru(X, h_pre[None, None, :].expand(1, len(sl), -1).contiguous())
                for s, pv in zip(sl, net.p_from_hidden(out[:, -1]).numpy()):
                    P[key(s)].append(float(pv))
    return dict(completed=done, drop_rate=1 - done / n,
                suffixes={k: dict(mean=float(np.mean(v)), sd=float(np.std(v))) if v else None for k, v in P.items()})


def main():
    seed = int(sys.argv[sys.argv.index("--seed") + 1])
    torch.set_num_threads(1)
    os.makedirs(OUT, exist_ok=True)
    net = load(seed)
    out = dict(seed=seed, contexts={c: ctx_battery(net, seed, c) for c in CTX})
    json.dump(out, open(os.path.join(OUT, f"ctx_s{seed}.json"), "w"), indent=1)
    print(seed, {c: v["completed"] for c, v in out["contexts"].items()})


if __name__ == "__main__":
    main()
