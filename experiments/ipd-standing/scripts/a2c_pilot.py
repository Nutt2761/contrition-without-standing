"""A2C training-health pilot (PROTOCOL_v2 C9). Only seeds 99 (and 98 if v2.1)
are allowed here. Outputs reward per opponent, entropy, value loss, grad norm.

usage: python -I scripts/a2c_pilot.py --seed 99 --lr 3e-4 [--budget N]
"""
from __future__ import annotations

import json
import os
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from ipd_standing.a2c import BUDGET, train  # noqa: E402

ALLOWED_SEEDS = {98, 99}
TFT_MIN, ALLD_MAX = 2.5, 1.2


def arg(name, default, cast):
    return cast(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default


def health(log, window=1_000_000):
    end = log[-1]["steps"]
    per = defaultdict(lambda: [0.0, 0])
    for r in log:
        if r["steps"] > end - window:
            for k, (s, n) in r["per_opp"].items():
                per[k][0] += s
                per[k][1] += n
    rew = {k: s / n for k, (s, n) in per.items()}
    return rew, rew["TFT"] >= TFT_MIN and rew["ALLD"] <= ALLD_MAX


def main():
    seed = arg("--seed", 99, int)
    lr = arg("--lr", 3e-4, float)
    budget = arg("--budget", BUDGET, int)
    if seed not in ALLOWED_SEEDS:
        raise SystemExit("pilot may only use seed 99 (or 98 for v2.1); main seeds are forbidden here")
    out = os.path.join(os.path.dirname(HERE), "runs", f"pilot_seed{seed}_lr{lr:g}")
    _, log, times = train(seed, lr, out, budget=budget, estimator="mc")  # v2/v2.1 spec
    rew, ok = health(log)
    ents = [r["entropy"] for r in log]
    k = max(1, len(ents) // 10)
    summary = dict(seed=seed, lr=lr, steps=log[-1]["steps"], updates=len(log),
                   reward_last1M=rew, health_pass=ok,
                   entropy_deciles=[sum(ents[i:i + k]) / len(ents[i:i + k]) for i in range(0, len(ents), k)],
                   value_loss_deciles=[sum(r["value_loss"] for r in log[i:i + k]) / len(log[i:i + k]) for i in range(0, len(log), k)],
                   grad_norm_deciles=[sum(r["grad_norm"] for r in log[i:i + k]) / len(log[i:i + k]) for i in range(0, len(log), k)],
                   ckpt_times=times)
    json.dump(summary, open(os.path.join(out, "health_summary.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k != "ckpt_times"}, indent=1))
    print("wall per 1e6 steps:", [round(t["interval_s"], 1) for t in times])


if __name__ == "__main__":
    main()
