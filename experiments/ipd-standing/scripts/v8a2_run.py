"""PROTOCOL_v8A2 runner.

usage: python -I scripts/v8a2_run.py --control LATCH|COUNTER --seed 0|1|2   (tool validation)
       python -I scripts/v8a2_run.py --agent --seed S                       (only after "run confirmatory")
"""
from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import torch  # noqa: E402

from battery_v6 import frequencies  # noqa: E402
from ipd_standing import v8a, v8a2  # noqa: E402

RUNS = os.path.join(os.path.dirname(HERE), "runs")


def main():
    seed = int(sys.argv[sys.argv.index("--seed") + 1])
    torch.set_num_threads(1)
    if "--agent" in sys.argv:
        from pipeline_v5 import load
        net = load(seed)
        b = json.load(open(os.path.join(RUNS, "v6", f"battery_s{seed}.json")))["suffixes"]
        nat4 = {k for k, v in b.items() if len(k.split()) == 4 and v["freq_per_1e5"] >= v8a.THR["nat"]}
        tag, outdir = f"agent_s{seed}", "v8a2_agents"
    else:
        c = sys.argv[sys.argv.index("--control") + 1]
        net = {"LATCH": v8a2.Latch, "COUNTER": v8a2.Counter}[c]()
        freq, _ = frequencies(net, seed)
        nat4 = {k for k, v in freq.items() if len(k.split()) == 4 and v >= v8a.THR["nat"]}
        tag, outdir = f"{c}_s{seed}", "v8a2_tool"
    res = v8a2.analyse(net, seed, nat4)
    os.makedirs(os.path.join(RUNS, outdir), exist_ok=True)
    json.dump(res, open(os.path.join(RUNS, outdir, f"{tag}.json"), "w"), indent=1, default=float)
    t1, t2 = res["test1"], res["test2"]
    print(tag, f"f_mid {t1['f_mid']:.3f} rho {t1['rho']:.3f} -> {t1['label']} | w {t2['w']} range {t2['range']:.3f} -> {t2['label']} | q_cross {t1['q_cross_P05']}")


if __name__ == "__main__":
    main()
