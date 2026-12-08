"""PROTOCOL_v8A §7: train BC controls (GATED, RSTAR, SHORTGATE x seeds 0-2),
check fidelity (held-out pool + ALLD), compute their natural set, and run the
H_A1/H_A2 tool on them. No agent checkpoints are touched.

usage: python -I scripts/v8a_tool.py --teacher GATED|RSTAR|SHORTGATE --seed 0|1|2
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import torch  # noqa: E402

from battery_v6 import frequencies  # noqa: E402
from ipd_standing import bc, v8a  # noqa: E402
from ipd_standing.env import Game, geometric_length  # noqa: E402
from ipd_standing.policies import ALLD  # noqa: E402
from ipd_standing.pools import heldout_pool  # noqa: E402

TEACHERS = {"GATED": v8a.GatedP, "RSTAR": v8a.RStarP, "SHORTGATE": v8a.ShortGateP}
OUT = os.path.join(os.path.dirname(HERE), "runs", "v8a_tool")


def fidelity(net, T, seed, eps=0.05, n_eps=40):
    pool = heldout_pool() + [("ALLD", ALLD)]
    agree = tot = 0
    alld_agree = alld_tot = 0
    for oi, (name, fac) in enumerate(pool):
        rng = np.random.default_rng([seed, 32, oi])
        for _ in range(n_eps):
            g = Game(T(), fac(), rng, eps)
            for _ in range(geometric_length(rng)):
                g.step()
            with torch.no_grad():
                pb = torch.sigmoid(net(torch.from_numpy(bc.seq_inputs(g.ha)[:-1])[None]))[0].numpy()
            a = (pb > 0.5) == (np.array(g.pc_a) > 0.5)
            agree += a.sum()
            tot += len(a)
            if name == "ALLD":
                alld_agree += a.sum()
                alld_tot += len(a)
    return dict(overall=float(agree / tot), alld=float(alld_agree / alld_tot), n=int(tot))


def train(T, seed, n_eps, epochs):
    torch.manual_seed(seed)
    data = bc.teacher_data(T, seed, n_eps=n_eps)
    net = bc.BCNet()
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    rng = np.random.default_rng([seed, 33])
    for _ in range(epochs):
        for X, Y, M in bc._batches(data, 64, rng):
            loss = (torch.nn.functional.binary_cross_entropy_with_logits(net(X), Y, reduction="none") * M).sum() / M.sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
    net.eval()
    return net


def main():
    teacher = sys.argv[sys.argv.index("--teacher") + 1]
    seed = int(sys.argv[sys.argv.index("--seed") + 1])
    torch.set_num_threads(1)
    os.makedirs(OUT, exist_ok=True)
    T = TEACHERS[teacher]
    net = train(T, seed, 3000, 30)
    fid = fidelity(net, T, seed)
    retry = False
    if fid["overall"] < 0.98:
        retry = True
        net = train(T, seed, 9000, 60)
        fid = fidelity(net, T, seed)
    torch.save(net.state_dict(), os.path.join(OUT, f"bc_{teacher}_s{seed}.pt"))
    usable = fid["overall"] >= 0.98
    res = dict(teacher=teacher, seed=seed, fidelity=fid, retry=retry, usable=usable)
    if usable:
        freq, rounds = frequencies(net, seed)
        nat = {L: [k for k, v in freq.items() if len(k.split()) == L and v >= v8a.THR["nat"]] for L in (1, 2, 3, 4)}
        res["n_nat"] = {L: len(v) for L, v in nat.items()}
        res["analysis"] = v8a.analyse(net, seed, nat, descriptive=True)
    json.dump(res, open(os.path.join(OUT, f"tool_{teacher}_s{seed}.json"), "w"), indent=1, default=float)
    a = res.get("analysis", {})
    print(teacher, seed, "fid", fid, "retry", retry, "A1", {k: a.get("H_A1", {}).get(k) for k in ("pass", "evaluable")})


if __name__ == "__main__":
    main()
