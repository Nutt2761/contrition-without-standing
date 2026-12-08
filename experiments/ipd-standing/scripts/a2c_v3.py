"""PROTOCOL_v3 A2C runs: D2, pilots C1-C3, and (only with --main) main seeds.

usage: python -I scripts/a2c_v3.py --config D2|C1|C2|C3 --seed S [--main]
Pilot/D2 outputs: health metrics only. Main runs: train + save final ckpt only
(gates are run separately by scripts/pipeline_v3.py).
"""
from __future__ import annotations

import json
import os
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from ipd_standing.a2c import eval_reward, train  # noqa: E402
from ipd_standing.policies import ALLD, TFT  # noqa: E402
from ipd_standing.pools import train_pool  # noqa: E402

PILOT_SEEDS = {"D2": {96}, "C1": {90, 91}, "C2": {92, 93}, "C3": {94, 95}}
LR = {"D2": 3e-4, "C1": 3e-4, "C2": 3e-4, "C3": 1e-3}


def c2_weights(pool):
    w = []
    for name, _ in pool:
        if name in ("TFT", "CTFT", "WSLS", "GTFT"):
            w.append(0.175)
        elif name == "ALLD":
            w.append(0.10)
        elif name == "ALLC":
            w.append(0.05)
        else:
            w.append(0.0075)
    assert abs(sum(w) - 1) < 1e-9
    return w


def config(cfg):
    if cfg == "D2":
        return [("TFT", TFT)], None
    pool = train_pool()
    return pool, (None if cfg == "C1" else c2_weights(pool))


def deciles(xs):
    k = max(1, len(xs) // 10)
    return [float(np.mean(xs[i:i + k])) for i in range(0, len(xs), k)]


def main():
    cfg = sys.argv[sys.argv.index("--config") + 1]
    seed = int(sys.argv[sys.argv.index("--seed") + 1])
    is_main = "--main" in sys.argv
    if is_main:
        assert seed in range(5) and cfg in ("C1", "C2", "C3")
        out = os.path.join(os.path.dirname(HERE), "runs", f"main_{cfg}_seed{seed}")
    else:
        assert seed in PILOT_SEEDS[cfg], "seed not allowed for this config"
        out = os.path.join(os.path.dirname(HERE), "runs", f"v3_{cfg}_seed{seed}")
    pool, w = config(cfg)
    net, log, times = train(seed, LR[cfg], out, pool=pool, weights=w)
    if is_main:
        print(json.dumps(dict(cfg=cfg, seed=seed, steps=log[-1]["steps"], wall=times[-1]["wall_s"])))
        return
    net.eval()
    end = log[-1]["steps"]
    per = defaultdict(lambda: [0.0, 0])
    last = [r for r in log if r["steps"] > end - 1_000_000]
    for r in last:
        for k, (s, n) in r["per_opp"].items():
            per[k][0] += s
            per[k][1] += n
    final_tft = eval_reward(net, TFT, seed, 0)
    final_alld = eval_reward(net, ALLD, seed, 1) if cfg != "D2" else None
    health = final_tft >= 2.5 and (cfg == "D2" or final_alld <= 1.2)
    summ = dict(cfg=cfg, seed=seed, lr=LR[cfg], steps=end, final_reward_vs_TFT=final_tft,
                final_reward_vs_ALLD=final_alld, health_pass=health,
                train_window_reward={k: s / n for k, (s, n) in per.items()},
                ev_last1M=float(np.mean([r["explained_var"] for r in last])),
                entropy_deciles=deciles([r["entropy"] for r in log]),
                value_loss_deciles=deciles([r["value_loss"] for r in log]),
                ev_deciles=deciles([r["explained_var"] for r in log]),
                wall_per_1M=[t["interval_s"] for t in times])
    json.dump(summ, open(os.path.join(out, "health_summary.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in summ.items() if k not in ("train_window_reward",)}, default=float))
    print("train-window reward:", {k: round(v, 3) for k, v in summ["train_window_reward"].items() if not k.startswith("M1")})


if __name__ == "__main__":
    main()
