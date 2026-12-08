"""PROTOCOL_v4 Part 5: main seeds 0-4 of the v4.1-selected config ->
G0 (v2) -> G1 -> G2 (v3 tool + W4 sampling). Stops at the first failed gate.
Descriptive (always): G1 probe-history frequency in own (C2-weighted) rollouts,
memory-1/2 LL gaps on held-out trajectories.

usage: python -I scripts/pipeline_v4.py --alg A2C|PPO --gamma G --lr LR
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

from ipd_standing import g0, g1  # noqa: E402
from ipd_standing.bc import GRUPolicy  # noqa: E402
from ipd_standing.env import Game, geometric_length  # noqa: E402
from ipd_standing.g2 import rollout_states  # noqa: E402
from ipd_standing.g2v3 import g2v3_evaluate  # noqa: E402
from ipd_standing.pg_v4 import NetV4  # noqa: E402
from ipd_standing.pools import heldout_pool, train_pool  # noqa: E402
from search_v4 import c2_weights  # noqa: E402

SEEDS = (0, 1, 2, 3, 4)
C, D = True, False


def freq_c2(agent, seed, n_eps=1000, eps=0.05):
    pool = train_pool()
    w = np.asarray(c2_weights(pool))
    rng = np.random.default_rng([seed, 12, 0])
    n_err = n_ret = rounds = 0
    for _ in range(n_eps):
        g = Game(agent, pool[rng.choice(len(pool), p=w)][1](), rng, eps)
        for _ in range(geometric_length(rng)):
            g.step()
        h, ia = g.ha, g.int_a
        rounds += len(h)
        for t in range(1, len(h)):
            if h[t - 1] == (D, C) and h[t] == (C, D):
                if ia[t - 1]:
                    n_err += 1
                elif t >= 2 and h[t - 2] == (C, D):
                    n_ret += 1
    return dict(err_per_1000=1000 * n_err / rounds, ret_per_1000=1000 * n_ret / rounds, rounds=rounds)


def g2_w4(net, seed, cap_eps=20_000, target=30):
    """W4: add batches of 40 eps/opponent to both pools until both tests have
    >= target distinct donor and recipient histories (after gap filter), or
    total episodes >= cap_eps."""
    tp, hp = train_pool(), heldout_pool()
    tr = rollout_states(net, GRUPolicy, tp, seed, 21)
    ho = rollout_states(net, GRUPolicy, hp, seed, 22)
    total = 40 * (len(tp) + len(hp))
    batch = 0
    while True:
        res = g2v3_evaluate(net, GRUPolicy, seed, tr=tr, ho=ho)
        ok = all(res[t]["evaluable"] and res[t]["n_donor_hist"] >= target and res[t]["n_recipient_hist"] >= target
                 for t in ("opp", "own"))
        if ok or total >= cap_eps:
            res["sampling"] = dict(total_episodes=total, batches_added=batch, target_reached=ok)
            return res
        batch += 1
        tr += rollout_states(net, GRUPolicy, tp, seed, 21, batch=batch)
        ho += rollout_states(net, GRUPolicy, hp, seed, 22, batch=batch)
        total += 40 * (len(tp) + len(hp))


def main():
    alg = sys.argv[sys.argv.index("--alg") + 1]
    gamma = float(sys.argv[sys.argv.index("--gamma") + 1])
    lr = float(sys.argv[sys.argv.index("--lr") + 1])
    torch.set_num_threads(1)
    runs = os.path.join(os.path.dirname(HERE), "runs")
    nets = {}
    for s in SEEDS:
        net = NetV4()
        net.load_state_dict(torch.load(os.path.join(runs, f"main_v4_{alg}_g{gamma:g}_lr{lr:g}_s{s}", "final.pt")))
        net.eval()
        nets[s] = net
    out = dict(config=dict(alg=alg, gamma=gamma, lr=lr))
    # descriptive, any stage
    out["descriptive"] = {}
    for s in SEEDS:
        tagged = g1.collect_heldout_tagged(GRUPolicy(nets[s]), seed=s)
        out["descriptive"][s] = dict(
            freq=freq_c2(GRUPolicy(nets[s]), s),
            memk={sub: [g1.memory_k_fit(tagged[sub], k)["gap_per_decision"] for k in (1, 2)] for sub in ("named", "m1", "pooled")})
    # G0
    per_seed, summ = g0.g0_evaluate_v2(lambda s: GRUPolicy(nets[s]))
    out["G0"] = dict(per_seed=per_seed, summary=summ)
    path = os.path.join(runs, f"pipeline_v4_{alg}_g{gamma:g}_lr{lr:g}.json")
    if not summ["G0"]:
        out["stopped_at"] = "G0"
        out["claim"] = "G0 failed: no G1/G2 run"
        json.dump(out, open(path, "w"), indent=1, default=float)
        print(json.dumps(out["G0"]["summary"]), "STOP at G0")
        return
    # G1
    pr = {s: g1.probe(GRUPolicy(nets[s])) for s in SEEDS}
    g1_pass = sum(pr[s]["pass_"] for s in SEEDS) >= 4
    out["G1"] = dict(per_seed=pr, pass_=g1_pass)
    if not g1_pass:
        out["stopped_at"] = "G1"
        out["claim"] = "G1 failed: no G2 run"
        json.dump(out, open(path, "w"), indent=1, default=float)
        print("STOP at G1", {s: round(pr[s]["diff"], 3) for s in SEEDS})
        return
    # G2
    g2r = {s: g2_w4(nets[s], s) for s in SEEDS}
    opp_n = sum(g2r[s]["opp"]["pass"] for s in SEEDS)
    own_n = sum(g2r[s]["own"]["pass"] for s in SEEDS)
    if opp_n >= 4 and own_n >= 4:
        claim = "CTFT-like standing: standing-mediated, not yet distinguished from an equivalent finite lookup"
    elif opp_n >= 4:
        claim = "opponent-standing variable only: standing-mediated, not yet distinguished from an equivalent finite lookup"
    else:
        claim = "no evidence of standing mediation"
    out["G2"] = dict(per_seed=g2r, opp_pass_seeds=opp_n, own_pass_seeds=own_n)
    out["claim"] = claim
    json.dump(out, open(path, "w"), indent=1, default=float)
    print("G2 opp pass", opp_n, "own pass", own_n, "->", claim)


if __name__ == "__main__":
    main()
