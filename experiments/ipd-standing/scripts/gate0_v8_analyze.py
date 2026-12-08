"""GATE0_v8 analysis: top-15 Delta, standing-favouring set, P8, A(P8),
sensitivity, top-3 trajectories, G1-pattern frequencies under P8."""
from __future__ import annotations

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import gate0_v8 as g  # noqa: E402
from ipd_standing.env import Game, geometric_length  # noqa: E402
from ipd_standing.policies import CTFT, Policy  # noqa: E402
from ipd_standing.pools import train_pool  # noqa: E402

RES = os.path.join(os.path.dirname(HERE), "results", "gate0_v8.json")
FAM_ORDER = {"i": 0, "ii": 1, "iii": 2}


def spec_of(r):
    k, a = r["spec"]
    return (k, tuple(a) if isinstance(a, list) else a)


class FSMPolicy(Policy):
    def __init__(self, fsm, name):
        self.fsm, self.name = fsm, name
        super().__init__()

    def _init(self):
        self.s = self.fsm[0]

    def _update(self, my, opp, t):
        self.s = self.fsm[2](self.s, my, opp)

    def _p(self):
        return self.fsm[1](self.s)


def traj(agent, opp, rounds=8):
    sa, so = g.warm(agent), g.warm(opp)
    seq = []
    for t in range(rounds + 1):
        m = agent[1](sa) >= 0.5 if t > 0 else False  # injected own error at t=0
        o = opp[1](so) >= 0.5
        seq.append(("C" if m else "D") + ("C" if o else "D"))
        sa, so = agent[2](sa, m, o), opp[2](so, o, m)
    return " ".join(seq)


def pool_A(res, c2w, added, w_add):
    w = {k: v * (1 - w_add) for k, v in c2w.items()}
    for r in added:
        w[r["name"]] = w.get(r["name"], 0.0) + w_add / len(added)
    by = {}
    for r in res:
        by.setdefault(r["name"], r)  # C2 entries share names with named family; values identical
    return float(sum(wt * max(0.0, by[n]["best_S"] - by[n]["best_M2"]) for n, wt in w.items())), w


def select(fav, K):
    out, fam = [], {}
    for r in fav:
        if len(out) >= K:
            break
        if fam.get(r["family"], 0) >= 2:
            continue
        out.append(r)
        fam[r["family"]] = fam.get(r["family"], 0) + 1
    return out


def main():
    d = json.load(open(RES))
    res = d["opponents"]
    space = [r for r in res if r["family"] in FAM_ORDER]
    c2ops, c2w = g.c2_opponents()
    ranked = sorted(space, key=lambda r: (-r["delta"], FAM_ORDER[r["family"]], r["name"]))
    fav = [r for r in ranked if r["delta"] >= 0.10 and r["V_CTFT"] >= 2.0 and r["coop_vs_CTFT"] >= 0.5]
    out = dict(regression=d["regression"], n_space=len(space), n_favouring=len(fav),
               top15=ranked[:15], favouring=[r["name"] for r in fav])
    K = min(4, len(fav))
    added = select(fav, K)
    if fav:
        A, w = pool_A(res, c2w, added, 0.40)
    else:
        A, w = 0.0, dict(c2w)
    out.update(K=K, added=[r["name"] for r in added], P8_weights=w, A_P8=A,
               gate_pass=bool(len(fav) >= 1 and A >= 0.05))
    # sensitivity (descriptive)
    sens = {}
    for k in (1, 2, 3, 4):
        for wa in (0.2, 0.4, 0.6):
            sel = select(fav, min(k, len(fav)))
            sens[f"K{k}_w{int(wa * 100)}"] = pool_A(res, c2w, sel, wa)[0] if sel else 0.0
    out["sensitivity"] = sens
    # top-3 trajectories (noise-free, own error at t=0)
    tr = []
    for r in ranked[:3]:
        o = g.build(spec_of(r))
        pol = int(r["best_M2_policy"][::-1], 2)
        best_s = g.build(("named", "CTFT")) if r["best_S_strategy"] == "CTFT" else g.qstrat(tuple(int(c) for c in r["best_S_strategy"][1:]))
        tr.append(dict(name=r["name"], ctft=traj(g.ctft(), o), best_S=traj(best_s, o), best_M2=traj(g.m2_policy_fsm(pol), o)))
    out["trajectories"] = tr
    # G1-pattern frequencies: scripted CTFT vs P8 at eps=0.05
    if fav:
        pool = [(n, f) for n, f in train_pool()]
        names = [n for n, _ in pool]
        weights = [w[n] for n in names]
        for r in added:
            if r["name"] not in names:
                sp = spec_of(r)
                pool.append((r["name"], (lambda sp=sp, nm=r["name"]: FSMPolicy(g.build(sp), nm))))
                weights.append(w[r["name"]])
        weights = np.asarray(weights) / sum(weights)
        rng = np.random.default_rng([8, 301])
        n_ret = n_err = rounds = 0
        for _ in range(20_000):
            gm = Game(CTFT(), pool[rng.choice(len(pool), p=weights)][1](), rng, 0.05)
            for _ in range(geometric_length(rng)):
                gm.step()
            h = gm.ha
            rounds += len(h)
            for t in range(2, len(h)):
                win = h[t - 2:t + 1]
                if win == [(True, False), (False, True), (True, False)]:
                    n_ret += 1
                if win == [(True, True), (False, True), (True, False)]:
                    n_err += 1
        out["g1_freq_per_1000"] = dict(h_ret_CD_DC_CD=1000 * n_ret / rounds, h_err_CC_DC_CD=1000 * n_err / rounds, rounds=rounds)
    json.dump(out, open(os.path.join(os.path.dirname(HERE), "results", "gate0_v8_analysis.json"), "w"), indent=1, default=float)
    print("regression", d["regression"], "| favouring", len(fav), "| added", out["added"], "| A(P8)", round(A, 4), "| GATE", out["gate_pass"])
    print("top-15:")
    for r in ranked[:15]:
        print(f"  {r['family']:3s} {r['name']:14s} Δ {r['delta']:+.4f} bestS {r['best_S']:.4f} ({r['best_S_strategy']}) bestM2 {r['best_M2']:.4f} ({r['best_M2_policy']}) V_CTFT {r['V_CTFT']:.4f} V_R* {r['V_RSTAR']:.4f} coop|CTFT {r['coop_vs_CTFT']:.3f}")
    print("sensitivity", {k: round(v, 4) for k, v in sens.items()})
    for t in tr:
        print(" traj", t)
    if "g1_freq_per_1000" in out:
        print(" G1 freq", out["g1_freq_per_1000"])
    print(" max Δ overall", max(r["delta"] for r in res), "| #Δ>=0.10", sum(r["delta"] >= 0.10 for r in space),
          "| #Δ>=0.05", sum(r["delta"] >= 0.05 for r in space))


if __name__ == "__main__":
    main()
