"""PROTOCOL_v6 A: history battery + natural suffix frequencies for one seed.

usage: python -I scripts/battery_v6.py --seed S   -> runs/v6/battery_sS.json
"""
from __future__ import annotations

import itertools
import json
import os
import sys
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import torch  # noqa: E402

from ipd_standing import v5  # noqa: E402
from ipd_standing.bc import GRUPolicy, seq_inputs  # noqa: E402
from ipd_standing.env import Game, geometric_length  # noqa: E402
from ipd_standing.policies import TFT  # noqa: E402
from ipd_standing.pools import train_pool  # noqa: E402
from pipeline_v5 import load  # noqa: E402
from search_v4 import c2_weights  # noqa: E402

OUTC = [(True, True), (True, False), (False, True), (False, False)]
OUT = os.path.join(os.path.dirname(HERE), "runs", "v6")


def key(s):
    return " ".join(("C" if a else "D") + ("C" if b else "D") for a, b in s)


def onehot_seq(s):
    x = np.zeros((len(s), 5), np.float32)
    for t, (m, o) in enumerate(s):
        x[t, (0 if m else 2) + (0 if o else 1)] = 1.0
    return x


def battery(net, seed, n=100):
    suffixes = {L: list(itertools.product(OUTC, repeat=L)) for L in (1, 2, 3, 4)}
    P = {key(s): [] for L in suffixes for s in suffixes[L]}
    done = 0
    for j in range(n):
        rng = np.random.default_rng([seed, 211, j])
        g = Game(GRUPolicy(net), TFT(), rng, 0.0)
        if v5.natural_warmup(g) is None:
            continue
        done += 1
        with torch.no_grad():
            h_pre = net.hidden_seq(torch.from_numpy(seq_inputs(g.ha))[None])[0, -1]
            for L, sl in suffixes.items():
                X = torch.from_numpy(np.stack([onehot_seq(s) for s in sl]))
                out, _ = net.gru(X, h_pre[None, None, :].expand(1, len(sl), -1).contiguous())
                p = net.p_from_hidden(out[:, -1]).numpy()
                for s, pv in zip(sl, p):
                    P[key(s)].append(float(pv))
    return {k: dict(mean=float(np.mean(v)), sd=float(np.std(v))) for k, v in P.items()}, done


def frequencies(net, seed, n_eps=20_000, eps=0.05):
    pool = train_pool()
    w = np.asarray(c2_weights(pool))
    rng = np.random.default_rng([seed, 212])
    cnt = Counter()
    rounds = 0
    pol = GRUPolicy(net)
    for _ in range(n_eps):
        g = Game(pol, pool[rng.choice(len(pool), p=w)][1](), rng, eps)
        for _ in range(geometric_length(rng)):
            g.step()
        h = g.ha
        rounds += len(h)
        for t in range(1, len(h)):
            for L in range(1, min(4, t) + 1):
                cnt[key(h[t - L:t])] += 1
    return {k: v / rounds * 1e5 for k, v in cnt.items()}, rounds


def main():
    seed = int(sys.argv[sys.argv.index("--seed") + 1])
    torch.set_num_threads(1)
    os.makedirs(OUT, exist_ok=True)
    net = load(seed)
    bat, done = battery(net, seed)
    freq, rounds = frequencies(net, seed)
    out = dict(seed=seed, warmups_completed=done, rollout_rounds=rounds,
               suffixes={k: dict(**v, freq_per_1e5=freq.get(k, 0.0)) for k, v in bat.items()})
    json.dump(out, open(os.path.join(OUT, f"battery_s{seed}.json"), "w"), indent=1)
    print(seed, "warmups", done, "rounds", rounds)


if __name__ == "__main__":
    main()
