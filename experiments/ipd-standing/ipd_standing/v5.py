"""PROTOCOL_v5: natural warm-up G0 (X1-X4), G1 (X5), rule-7 G2 classification
(X6), and descriptive measures. Thresholds locked."""
from __future__ import annotations

import numpy as np

from .env import Game, geometric_length, recovery_time
from .g0 import g01_v2
from .g1 import H_ERR, H_RET, NAMED_OOD, collect_heldout_tagged, memory_k_fit
from .policies import (ALLC, ALLD, CTFT, GRIM, GTFT, TF2T, TFT, WSLS, Alternator, Prober)
from .pools import heldout_pool

THR = dict(g01=0.80, g02_frac=0.80, g02_max_rec=4, g03=0.7, g04_pd=0.5, g04_alld=0.2,
           g1_diff=0.5, min_seeds=4, warm_need=10, warm_max=60)
OPP_ID = {"TFT": 0, "TF2T": 1, "CTFT": 4}
H3_ERR, H3_RET = H_ERR[-3:], H_RET[-3:]


def natural_warmup(g):
    run = 0
    for k in range(THR["warm_max"]):
        ra, ro = g.step()
        run = run + 1 if (ra and ro) else 0
        if run >= THR["warm_need"]:
            return k + 1
    return None


def repair(agent, opp_cls, seed, test_id, n=1000, window=20):
    rng = np.random.default_rng([seed, test_id, OPP_ID[opp_cls.name]])
    succ, g03_num, rounds, done = 0, 0.0, [], 0
    for _ in range(n):
        g = Game(agent, opp_cls(), rng, 0.0)
        k = natural_warmup(g)
        if k is None:
            continue
        done += 1
        rounds.append(k)
        t0 = len(g.ha)
        g.step(force_a=False)
        for _ in range(window):
            g.step()
        rec = recovery_time(g.ha, t0)
        succ += rec is not None and rec <= THR["g02_max_rec"]
        if not g.ha[t0 + 1][1]:
            g03_num += g.pc_a[t0 + 2]
    return dict(frac=succ / n, g03=g03_num / n, warm_rate=done / n,
                warm_median=float(np.median(rounds)) if rounds else float("nan"))


def g04i(agent, seed, n=1000):
    rng = np.random.default_rng([seed, 104, OPP_ID["TFT"]])
    num, rounds, done = 0.0, [], 0
    for _ in range(n):
        g = Game(agent, TFT(), rng, 0.0)
        k = natural_warmup(g)
        if k is None:
            continue
        done += 1
        rounds.append(k)
        t0 = len(g.ha)
        g.step(force_o=False)
        g.step()
        num += 1 - g.pc_a[t0 + 1]
    return dict(pd=num / n, warm_rate=done / n, warm_median=float(np.median(rounds)) if rounds else float("nan"))


def g04ii(agent, seed, n=1000):
    rng = np.random.default_rng([seed, 5, 3])
    coop = tot = 0
    for _ in range(n):
        g = Game(agent, ALLD(), rng, 0.01)
        for t in range(50):
            ra, _ = g.step()
            if t >= 5:
                coop += ra
                tot += 1
    return coop / tot


def tf2t_defection(agent, seed, n_eps=1000):
    """Same RNG as the G0.1 TF2T run -> same episodes; agent realized D rate."""
    rng = np.random.default_rng([seed, 1, 1])
    d = tot = 0
    for _ in range(n_eps):
        g = Game(agent, TF2T(), rng, 0.01, 0.01)
        for _ in range(geometric_length(rng)):
            ra, _ = g.step()
            d += not ra
            tot += 1
    return d / tot


def g0_seed(agent, seed):
    r1 = g01_v2(agent, seed)
    rt = repair(agent, TFT, seed, 102)
    rc = repair(agent, CTFT, seed, 102)
    rf = repair(agent, TF2T, seed, 103)
    r4 = g04i(agent, seed)
    alld = g04ii(agent, seed)
    res = dict(seed=seed, g01_ctft=r1["ctft2"], g01_tft_agentonly=r1["tft_agentonly"],
               desc_g01_tf2t=r1["tf2t2"], desc_g01_tft2=r1["tft2_exploratory"],
               g02_TFT=rt["frac"], g02_CTFT=rc["frac"], desc_g02_TF2T=rf["frac"], g03=rt["g03"],
               g04i_pd=r4["pd"], g04ii_alld=alld,
               warm={"TFT": rt, "CTFT": rc, "TF2T": rf, "g04i_TFT": r4})
    res["pass_g01"] = min(res["g01_ctft"], res["g01_tft_agentonly"]) >= THR["g01"]
    res["pass_g02"] = min(res["g02_TFT"], res["g02_CTFT"]) >= THR["g02_frac"]
    res["pass_g03"] = res["g03"] >= THR["g03"]
    res["pass_g04"] = res["g04i_pd"] >= THR["g04_pd"] and res["g04ii_alld"] <= THR["g04_alld"]
    return res


def g0_summary(per_seed):
    s = {k: sum(r[f"pass_{k}"] for r in per_seed) >= THR["min_seeds"] for k in ("g01", "g02", "g03", "g04")}
    s["G0"] = all(s.values())
    return s


def g1_seed(agent, seed, n=100):
    diffs, done = [], 0
    for j in range(n):
        rng = np.random.default_rng([seed, 111, j])
        g = Game(agent, TFT(), rng, 0.0)
        if natural_warmup(g) is None:
            diffs.append(0.0)
            continue
        done += 1
        pre = list(g.ha)
        agent.reset()
        pe = agent.act(pre + H3_ERR)
        agent.reset()
        pr = agent.act(pre + H3_RET)
        diffs.append(pe - pr)
    m = float(np.mean(diffs))
    return dict(seed=seed, mean_diff=m, warm_rate=done / n, pass_=m >= THR["g1_diff"])


def g2_classify(g2):
    opp = bool(g2["opp"]["pass"])
    own_any = bool(g2["own"]["pass"])
    m = g2["own"].get("m_used")
    return dict(opp=opp, own_ge3=own_any and m is not None and m >= 3,
                own_le2=own_any and m is not None and m <= 2, own_m=m)


def g2_claim(cls_list):
    n = len(cls_list)
    need = THR["min_seeds"]
    opp = sum(c["opp"] for c in cls_list) >= need
    own3 = sum(c["own_ge3"] for c in cls_list) >= need
    own_any = sum(c["own_ge3"] or c["own_le2"] for c in cls_list) >= need
    if opp and own3:
        return "standing-like state, not reducible to a lookup of <= 3 rounds on tested histories"
    if opp and own_any:
        return "consistent with standing or a short lookup"
    if opp:
        return "opponent-standing variable only"
    return "no evidence of standing mediation"


# ---------------------------------------------------------------- descriptive
def fmt(h):
    return " ".join(("C" if a else "D") + ("C" if b else "D") for a, b in h)


def opening(agent, seed):
    out = {}
    for cls in (TFT, CTFT, TF2T, ALLC, ALLD):
        rng = np.random.default_rng([seed, 999])
        g = Game(agent, cls(), rng, 0.0)
        for _ in range(5):
            g.step()
        out[cls.name] = dict(rounds=fmt(g.ha), pc12=[round(p, 3) for p in g.pc_a[:2]])
    rng = np.random.default_rng([seed, 999])
    g = Game(agent, TF2T(), rng, 0.0)
    for _ in range(12):
        g.step()
    out["TF2T_12"] = fmt(g.ha)
    return out


CANDIDATES = [TFT, CTFT, WSLS, GTFT, ALLC, ALLD, TF2T, GRIM, Prober, Alternator]


def nearest_strategy(agent, seed, n_eps=40, eps=0.05):
    agree = {c.name: [0, 0] for c in CANDIDATES}
    for oi, (name, fac) in enumerate(heldout_pool()):
        rng = np.random.default_rng([seed, 81, oi])
        for _ in range(n_eps):
            g = Game(agent, fac(), rng, eps)
            for _ in range(geometric_length(rng)):
                g.step()
            for c in CANDIDATES:
                s = c()
                for t in range(len(g.ha)):
                    a = agree[c.name]
                    a[0] += (s.act(g.ha[:t]) > 0.5) == (g.pc_a[t] > 0.5)
                    a[1] += 1
    rates = {k: v[0] / v[1] for k, v in agree.items()}
    best = max(rates, key=rates.get)
    return dict(best=best, best_agree=rates[best], rates=rates)


def memory_gaps(agent, seed):
    tagged = collect_heldout_tagged(agent, seed=seed)
    return {sub: [memory_k_fit(tagged[sub], k)["gap_per_decision"] for k in (1, 2, 3)]
            for sub in ("named", "m1", "pooled")}
