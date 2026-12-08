"""PROTOCOL_v5 pipeline.

usage: python -I scripts/pipeline_v5.py --label confirmatory   (seeds 5-9, gated)
       python -I scripts/pipeline_v5.py --label exploratory    (seeds 0-4, all gates run)
Each seed's descriptive block and G0 run in parallel worker processes.
"""
from __future__ import annotations

import json
import os
import sys
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

RUNS = os.path.join(os.path.dirname(HERE), "runs")
TAG = "PPO_g0.9_lr0.0003"


def load(seed):
    import torch
    from ipd_standing.pg_v4 import NetV4
    torch.set_num_threads(1)
    net = NetV4()
    net.load_state_dict(torch.load(os.path.join(RUNS, f"main_v4_{TAG}_s{seed}", "final.pt")))
    net.eval()
    return net


def stage_g0_desc(seed):
    from ipd_standing import v5
    from ipd_standing.bc import GRUPolicy
    from pipeline_v4 import freq_c2
    net = load(seed)
    pol = GRUPolicy(net)
    g0 = v5.g0_seed(pol, seed)
    desc = dict(opening=v5.opening(GRUPolicy(net), seed),
                nearest=v5.nearest_strategy(GRUPolicy(net), seed),
                tf2t_defection=v5.tf2t_defection(GRUPolicy(net), seed),
                memk=v5.memory_gaps(GRUPolicy(net), seed),
                freq=freq_c2(GRUPolicy(net), seed))
    return seed, g0, desc


def stage_g1(seed):
    from ipd_standing import v5
    from ipd_standing.bc import GRUPolicy
    return seed, v5.g1_seed(GRUPolicy(load(seed)), seed)


def stage_g2(seed):
    from ipd_standing import v5
    from pipeline_v4 import g2_w4
    res = g2_w4(load(seed), seed)
    return seed, res, v5.g2_classify(res)


def main():
    label = sys.argv[sys.argv.index("--label") + 1]
    seeds = (5, 6, 7, 8, 9) if label == "confirmatory" else (0, 1, 2, 3, 4)
    gated = label == "confirmatory"
    from ipd_standing import v5
    out = dict(label=label, seeds=seeds, config=TAG)
    with Pool(5) as p:
        r = p.map(stage_g0_desc, seeds)
    out["G0_per_seed"] = {s: g for s, g, _ in r}
    out["descriptive"] = {s: d for s, _, d in r}
    out["G0_summary"] = v5.g0_summary([g for _, g, _ in r])
    path = os.path.join(RUNS, f"pipeline_v5_{label}.json")
    if gated and not out["G0_summary"]["G0"]:
        out.update(stopped_at="G0", claim="G0 failed: no G1/G2 run")
        json.dump(out, open(path, "w"), indent=1, default=float)
        print("STOP at G0", out["G0_summary"])
        return
    with Pool(5) as p:
        r = p.map(stage_g1, seeds)
    out["G1_per_seed"] = dict(r)
    out["G1_pass"] = sum(x["pass_"] for _, x in r) >= v5.THR["min_seeds"]
    if gated and not out["G1_pass"]:
        out.update(stopped_at="G1", claim="G1 failed: no G2 run")
        json.dump(out, open(path, "w"), indent=1, default=float)
        print("STOP at G1", {s: round(x["mean_diff"], 3) for s, x in r})
        return
    with Pool(5) as p:
        r = p.map(stage_g2, seeds)
    out["G2_per_seed"] = {s: g for s, g, _ in r}
    out["G2_class"] = {s: c for s, _, c in r}
    out["claim"] = v5.g2_claim([c for _, _, c in r])
    json.dump(out, open(path, "w"), indent=1, default=float)
    print("G2 class", out["G2_class"], "->", out["claim"])


if __name__ == "__main__":
    main()
