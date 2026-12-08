"""PROTOCOL_v8A21 runner.

usage: python -I scripts/v8a21_run.py --control LATCH|COUNTER|COUNTERSOFT --seed 0|1|2
       python -I scripts/v8a21_run.py --agent --seed S     (only after "run confirmatory")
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
from ipd_standing import v8a, v8a21  # noqa: E402

RUNS = os.path.join(os.path.dirname(HERE), "runs")


def main():
    seed = int(sys.argv[sys.argv.index("--seed") + 1])
    torch.set_num_threads(1)
    agent = "--agent" in sys.argv
    if agent:
        from pipeline_v5 import load
        net = load(seed)
        b = json.load(open(os.path.join(RUNS, "v6", f"battery_s{seed}.json")))["suffixes"]
        nat4 = {k for k, v in b.items() if len(k.split()) == 4 and v["freq_per_1e5"] >= v8a.THR["nat"]}
        tag, outdir = f"agent_s{seed}", "v8a21_agents"
    else:
        c = sys.argv[sys.argv.index("--control") + 1]
        net = {"LATCH": v8a21.Latch2, "COUNTER": __import__("ipd_standing.v8a2", fromlist=["Counter"]).Counter,
               "COUNTERSOFT": v8a21.CounterSoft}[c]()
        freq, _ = frequencies(net, seed)
        nat4 = {k for k, v in freq.items() if len(k.split()) == 4 and v >= v8a.THR["nat"]}
        tag, outdir = f"{c}_s{seed}", "v8a21_tool"
    res = v8a21.analyse(net, seed, nat4, is_agent=agent)
    os.makedirs(os.path.join(RUNS, outdir), exist_ok=True)
    json.dump(res, open(os.path.join(RUNS, outdir, f"{tag}.json"), "w"), indent=1, default=float)
    t1, t2, pj = res["test1"], res["test2"], res["projected"]
    print(tag, f"f_mid {t1['f_mid']:.3f} rho {t1['rho']:.3f} -> {t1['label']} | median w {t2.get('median_w')} IQR {t2.get('iqr')} n {t2['n']} -> {t2['label']} | proj f_mid {pj.get('f_mid')} -> {pj.get('label')} | r_cross {t1['r_cross_P05']}")


if __name__ == "__main__":
    main()
