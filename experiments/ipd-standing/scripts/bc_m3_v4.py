"""PROTOCOL_v4 W6 (exploratory, non-gating): diagnose v3 BC-M3 and train
BC-M3-balanced (seeds 0-2), then G1 + G2 (v3 tool).

usage: python -I scripts/bc_m3_v4.py --diagnose
       python -I scripts/bc_m3_v4.py --balanced --seed S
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
import torch.nn.functional as F  # noqa: E402

from ipd_standing import g1  # noqa: E402
from ipd_standing.bc import BCNet, GRUPolicy, _batches, seq_inputs  # noqa: E402
from ipd_standing.env import Game, geometric_length  # noqa: E402
from ipd_standing.g1 import NAMED_OOD  # noqa: E402
from ipd_standing.g2v3 import g2v3_evaluate  # noqa: E402
from ipd_standing.policies import CTFT  # noqa: E402
from ipd_standing.pools import heldout_pool, train_pool  # noqa: E402
from tool_v3 import m3_table, make_m3  # noqa: E402

RUNS = os.path.join(os.path.dirname(HERE), "runs", "m3_v4")


def ctft_p(hist):
    c = CTFT()
    return c.act(list(hist))


def teacher_rollouts(M3, pool, rng, n_eps, keep_only_disagree=False):
    data = []
    for _ in range(n_eps):
        g = Game(M3(), pool[rng.integers(len(pool))][1](), rng, 0.05)
        for _ in range(geometric_length(rng)):
            g.step()
        c = CTFT()
        dis = np.array([(g.pc_a[t] > 0.5) != (c.act(g.ha[:t]) > 0.5) for t in range(len(g.ha))])
        if keep_only_disagree and not dis.any():
            continue
        data.append((seq_inputs(g.ha)[:-1], np.array(g.pc_a, np.float32), dis))
    return data


def fidelity_m3(net, M3, seed):
    tot = agr = dtot = dagr = 0
    ctft_agr_d = 0
    for oi, (name, fac) in enumerate(heldout_pool()):
        rng = np.random.default_rng([seed, 32, oi])
        for _ in range(40):
            g = Game(M3(), fac(), rng, 0.05)
            for _ in range(geometric_length(rng)):
                g.step()
            with torch.no_grad():
                pb = torch.sigmoid(net(torch.from_numpy(seq_inputs(g.ha)[:-1])[None]))[0].numpy()
            c = CTFT()
            for t in range(len(g.ha)):
                m3a, ca, na = g.pc_a[t] > 0.5, c.act(g.ha[:t]) > 0.5, pb[t] > 0.5
                tot += 1
                agr += na == m3a
                if m3a != ca:
                    dtot += 1
                    dagr += na == m3a
                    ctft_agr_d += na == ca
    return dict(overall=agr / tot, n_steps=tot, n_disagree=dtot,
                on_disagree_vs_M3=(dagr / dtot) if dtot else float("nan"),
                on_disagree_vs_CTFT=(ctft_agr_d / dtot) if dtot else float("nan"))


def train_weighted(data, seed, W, epochs=30, lr=1e-3):
    torch.manual_seed(seed)
    net = BCNet()
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    rng = np.random.default_rng([seed, 33])
    d2 = [(x, y) for x, y, _ in data]
    wmap = [np.where(d, W, 1.0).astype(np.float32) for _, _, d in data]
    for _ in range(epochs):
        # _batches yields per-batch tensors in a shuffled length-sorted order; rebuild weights alongside
        order = np.argsort([len(y) for _, y in d2])
        chunks = [order[i:i + 64] for i in range(0, len(order), 64)]
        rng.shuffle(chunks)
        for idx in chunks:
            T = max(len(d2[i][1]) for i in idx)
            X = np.zeros((len(idx), T, 5), np.float32)
            Y = np.zeros((len(idx), T), np.float32)
            Wt = np.zeros((len(idx), T), np.float32)
            for j, i in enumerate(idx):
                x, y = d2[i]
                X[j, :len(y)], Y[j, :len(y)], Wt[j, :len(y)] = x, y, wmap[i]
            X, Y, Wt = map(torch.from_numpy, (X, Y, Wt))
            loss = (F.binary_cross_entropy_with_logits(net(X), Y, reduction="none") * Wt).sum() / Wt.sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net


def fmt(h):
    return " ".join(("C" if a else "D") + ("C" if b else "D") for a, b in h)


def diagnose():
    table, agree = m3_table()
    M3 = make_m3(table)
    net = BCNet()
    net.load_state_dict(torch.load(os.path.join(os.path.dirname(HERE), "runs", "tool_v3", "bc_M3_s0.pt")))
    net.eval()
    fid = fidelity_m3(net, M3, 0)
    # re-run the v3 G2 evaluation deterministically to recover the pairs it used
    res, ho, pairs = g2v3_evaluate(net, GRUPolicy, 0, return_states=True)
    own = []
    for d, r in pairs["own"]:
        hd, hr = list(ho[d]["hist"]) + [(True, False)], list(ho[r]["hist"]) + [(True, False)]
        own.append(dict(m3_d=M3().act(hd), m3_r=M3().act(hr), ctft_d=ctft_p(hd), ctft_r=ctft_p(hr)))
    n = len(own)
    out = dict(m3_agreement_with_ctft=agree, fidelity_heldout=fid, g2_own_m=res["own"]["m_used"],
               g2_own_pairs=n,
               frac_m3_eq_ctft_donor=float(np.mean([o["m3_d"] == o["ctft_d"] for o in own])) if n else None,
               frac_m3_eq_ctft_recipient=float(np.mean([o["m3_r"] == o["ctft_r"] for o in own])) if n else None,
               frac_m3_predicts_difference=float(np.mean([o["m3_d"] != o["m3_r"] for o in own])) if n else None,
               frac_ctft_predicts_difference=float(np.mean([o["ctft_d"] != o["ctft_r"] for o in own])) if n else None,
               example_pairs=[(fmt(ho[d]["hist"][-4:]), fmt(ho[r]["hist"][-4:])) for d, r in pairs["own"][:3]])
    os.makedirs(RUNS, exist_ok=True)
    json.dump(out, open(os.path.join(RUNS, "diagnosis.json"), "w"), indent=1, default=float)
    print(json.dumps(out, indent=1, default=float))


def balanced(seed):
    table, _ = m3_table()
    M3 = make_m3(table)
    pool = train_pool()
    base = teacher_rollouts(M3, pool, np.random.default_rng([seed, 31]), 3000)
    hist = []
    for r in range(4):
        extra = teacher_rollouts(M3, pool, np.random.default_rng([seed, 35, r]), 3000 * (r + 1), keep_only_disagree=True)
        W = 50 * 2 ** r
        net = train_weighted(base + extra, seed, W)
        net.eval()
        fid = fidelity_m3(net, M3, seed)
        hist.append(dict(round=r, W=W, n_extra=len(extra), n_dis_train=int(sum(d.sum() for _, _, d in base + extra)), **fid))
        print(seed, hist[-1], flush=True)
        if fid["overall"] >= 0.98 and fid["on_disagree_vs_M3"] >= 0.98:
            break
    reached = hist[-1]["overall"] >= 0.98 and hist[-1]["on_disagree_vs_M3"] >= 0.98
    torch.save(net.state_dict(), os.path.join(RUNS, f"bc_M3bal_s{seed}.pt"))
    pr = g1.probe(GRUPolicy(net))
    g2 = g2v3_evaluate(net, GRUPolicy, seed)
    out = dict(seed=seed, rounds=hist, fidelity_reached=reached, g1=pr, g2=g2)
    json.dump(out, open(os.path.join(RUNS, f"m3bal_s{seed}.json"), "w"), indent=1, default=float)
    for t in ("opp", "own"):
        x = g2[t]
        print(seed, t, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in x.items()
                        if k not in ("per_class", "tried", "direction_counts")})


if __name__ == "__main__":
    torch.set_num_threads(1)
    os.makedirs(RUNS, exist_ok=True)
    if "--diagnose" in sys.argv:
        diagnose()
    else:
        balanced(int(sys.argv[sys.argv.index("--seed") + 1]))
