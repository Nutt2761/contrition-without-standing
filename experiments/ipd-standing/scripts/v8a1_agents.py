"""PROTOCOL_v8A (+v8A.1) Part 3: H_A1/H_A2 + descriptives on agent checkpoints.

usage: python -I scripts/v8a1_agents.py --seed S   -> runs/v8a1_agents/agent_sS.json
Natural set: TFT-context natural filter from runs/v6/battery_sS.json (>= 1 per 1e4).
"""
from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import torch  # noqa: E402

from ipd_standing import v8a, v8a1  # noqa: E402
from pipeline_v5 import load  # noqa: E402

RUNS = os.path.join(os.path.dirname(HERE), "runs")


def main():
    seed = int(sys.argv[sys.argv.index("--seed") + 1])
    torch.set_num_threads(1)
    net = load(seed)
    b = json.load(open(os.path.join(RUNS, "v6", f"battery_s{seed}.json")))["suffixes"]
    nat = {L: [k for k, v in b.items() if len(k.split()) == L and v["freq_per_1e5"] >= v8a.THR["nat"]] for L in (1, 2, 3, 4)}
    res = dict(seed=seed, n_nat={L: len(v) for L, v in nat.items()}, analysis=v8a1.analyse(net, seed, nat))
    os.makedirs(os.path.join(RUNS, "v8a1_agents"), exist_ok=True)
    json.dump(res, open(os.path.join(RUNS, "v8a1_agents", f"agent_s{seed}.json"), "w"), indent=1, default=float)
    a = res["analysis"]
    print(seed, {h: (a[h].get("pass"), round(a[h]["breadth"], 3)) for h in ("H_A1", "H_A2")})


if __name__ == "__main__":
    main()
