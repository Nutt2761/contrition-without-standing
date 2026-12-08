"""Train one BC control and run fidelity + G2 tool validation (PROTOCOL_v2 C5/C7).

usage: python -I scripts/bc_g2.py --teacher CTFT|WSLS|GTFT --seed 0|1|2
"""
from __future__ import annotations

import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import torch  # noqa: E402

from ipd_standing.bc import GRUPolicy, fidelity, train_bc  # noqa: E402
from ipd_standing.g2 import g2_evaluate, own_suffix_max  # noqa: E402
from ipd_standing.policies import CTFT, GTFT, WSLS  # noqa: E402

TEACHERS = {"CTFT": CTFT, "WSLS": WSLS, "GTFT": GTFT}


def main():
    teacher = sys.argv[sys.argv.index("--teacher") + 1]
    seed = int(sys.argv[sys.argv.index("--seed") + 1])
    torch.set_num_threads(1)
    out_dir = os.path.join(os.path.dirname(HERE), "runs", "bc")
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    cls = TEACHERS[teacher]
    net = train_bc(cls, seed)
    torch.save(net.state_dict(), os.path.join(out_dir, f"bc_{teacher}_s{seed}.pt"))
    net.eval()
    fid = fidelity(net, cls, seed)
    m_star, _ = own_suffix_max(9)
    g2 = g2_evaluate(net, GRUPolicy, seed, m_star)
    res = dict(teacher=teacher, seed=seed, fidelity=fid, g2=g2, wall_s=time.time() - t0)
    json.dump(res, open(os.path.join(out_dir, f"bc_{teacher}_s{seed}.json"), "w"), indent=1, default=float)
    print(teacher, seed, "fidelity", fid["pooled"], "wall", round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
