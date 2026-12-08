"""PROTOCOL_v4 W1 engineering search / confirmation (health only), and main
training (--main, only after the v4.1 lock).

usage: python -I scripts/search_v4.py --alg A2C|PPO --gamma 0.9|0.95 --lr 3e-4|1e-3 --seed S [--main] [--budget N]
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from ipd_standing.pg_v4 import health_v4, train  # noqa: E402
from ipd_standing.pools import train_pool  # noqa: E402

ENG_SEEDS = {100, 101, 102}
THR = dict(Ha=2.3969, Hb=1.2, Hc=2.4884, Hd=0.4)


def c2_weights(pool):
    w = [0.175 if n in ("TFT", "CTFT", "WSLS", "GTFT") else 0.10 if n == "ALLD"
         else 0.05 if n == "ALLC" else 0.0075 for n, _ in pool]
    assert abs(sum(w) - 1) < 1e-9
    return w


def arg(k, cast, default=None):
    return cast(sys.argv[sys.argv.index(k) + 1]) if k in sys.argv else default


def main():
    alg, gamma, lr, seed = arg("--alg", str), arg("--gamma", float), arg("--lr", float), arg("--seed", int)
    budget = arg("--budget", int, 30_000_000)
    is_main = "--main" in sys.argv
    # v4: main seeds 0-4; PROTOCOL_v5 X8: seeds 5-9; PROTOCOL_v7: seeds 10-14 (same v4.1 config)
    assert (seed in range(15)) if is_main else (seed in ENG_SEEDS)
    tag = f"{alg}_g{gamma:g}_lr{lr:g}_s{seed}"
    out = os.path.join(os.path.dirname(HERE), "runs", ("main_v4_" if is_main else "eng_v4_") + tag)
    pool = train_pool()
    w = c2_weights(pool)
    net, log, times = train(seed, alg, gamma, lr, out, pool, w, budget)
    if is_main:
        print(json.dumps(dict(tag=tag, steps=log[-1]["steps"], wall=times[-1]["wall_s"])))
        return
    net.eval()
    h = health_v4(net, pool, w, seed)
    last = [r for r in log if r["steps"] > log[-1]["steps"] - 1_000_000]
    h.update(tag=tag, alg=alg, gamma=gamma, lr=lr, seed=seed,
             ev_last1M=float(np.mean([r["explained_var"] for r in last])),
             train_entropy_end=float(np.mean([r["entropy"] for r in last])),
             wall_per_1M=float(np.mean([t["interval_s"] for t in times])),
             pass_Ha=h["Ha"] >= THR["Ha"], pass_Hb=h["Hb"] <= THR["Hb"],
             pass_Hc=h["Hc"] >= THR["Hc"], pass_Hd=h["Hd"] <= THR["Hd"])
    h["pass"] = all(h[f"pass_H{x}"] for x in "abcd")
    json.dump(h, open(os.path.join(out, "health_v4.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in h.items() if k != "per_opp"}))


if __name__ == "__main__":
    main()
