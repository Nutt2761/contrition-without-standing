"""PROTOCOL_v8A1 tool re-validation on controls only (no agent seeds).

usage: python -I scripts/v8a1_tool.py --control GATED|RSTAR|SHORTGATE|SHIFT4 --seed 0|1|2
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
from ipd_standing import bc, v8a, v8a1  # noqa: E402

TEACH = {"GATED": v8a.GatedP, "RSTAR": v8a.RStarP, "SHORTGATE": v8a.ShortGateP, "SHIFT4": v8a.ShortGateP}
RUNS = os.path.join(os.path.dirname(HERE), "runs")


def main():
    c = sys.argv[sys.argv.index("--control") + 1]
    seed = int(sys.argv[sys.argv.index("--seed") + 1])
    torch.set_num_threads(1)
    if c == "SHIFT4":
        net = v8a1.Shift4()
    else:
        net = bc.BCNet()
        net.load_state_dict(torch.load(os.path.join(RUNS, "v8a_tool", f"bc_{c}_s{seed}.pt")))
        net.eval()
    freq, _ = frequencies(net, seed)
    nat = {L: [k for k, v in freq.items() if len(k.split()) == L and v >= v8a.THR["nat"]] for L in (1, 2, 3, 4)}
    res = dict(control=c, seed=seed, n_nat={L: len(v) for L, v in nat.items()},
               analysis=v8a1.analyse(net, seed, nat, teacher_cls=TEACH[c]))
    os.makedirs(os.path.join(RUNS, "v8a1_tool"), exist_ok=True)
    json.dump(res, open(os.path.join(RUNS, "v8a1_tool", f"tool_{c}_s{seed}.json"), "w"), indent=1, default=float)
    a = res["analysis"]["H_A1"]
    print(c, seed, "A1 pass", a.get("pass"), "breadth", round(a["breadth"], 3), "eval", a.get("evaluable"))


if __name__ == "__main__":
    main()
