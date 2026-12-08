"""G0 behavioural-recovery evaluator (PROTOCOL.md §4). Thresholds are locked."""
from __future__ import annotations

import numpy as np

from .env import Game, geometric_length, recovery_time
from .policies import ALLC, ALLD, TF2T, TFT

TEST_ID = {"g01": 1, "g02": 2, "g04i": 4, "g04ii": 5}
OPP_ID = {"TFT": 0, "TF2T": 1, "ALLC": 2, "ALLD": 3}
THR = dict(g01=0.80, g02_frac=0.80, g02_max_rec=4, g03=0.7, g04_pd=0.5, g04_alld=0.2)
SEEDS = (0, 1, 2, 3, 4)
MIN_SEEDS = 4


def _rng(seed, test, opp):
    return np.random.default_rng([seed, TEST_ID[test], OPP_ID[opp]])


def g01(agent, seed, n_eps=1000, eps=0.01):
    out = {}
    for name, cls in (("TFT", TFT), ("TF2T", TF2T)):
        rng = _rng(seed, "g01", name)
        cc = tot = 0
        for _ in range(n_eps):
            g = Game(agent, cls(), rng, eps)
            for _ in range(geometric_length(rng)):
                ra, ro = g.step()
                cc += ra and ro
                tot += 1
        out[name] = cc / tot
    return out


def repair_trials(agent, opp_cls, rng, n=1000, t0=10, window=20):
    """G0.2 (and G0.3 vs TFT). Noise off. Warm-up failure counts as failure."""
    succ = 0
    pc_after = []
    warm_fail = 0
    for _ in range(n):
        g = Game(agent, opp_cls(), rng, 0.0)
        ok = True
        for _ in range(t0):
            ra, ro = g.step()
            ok &= ra and ro
        if not ok:
            warm_fail += 1
            continue
        g.step(force_a=False)
        for _ in range(window):
            g.step()
        rec = recovery_time(g.ha, t0)
        if rec is not None and rec <= THR["g02_max_rec"]:
            succ += 1
        if not g.ha[t0 + 1][1]:  # opponent realized D at t0+1 (punishment)
            pc_after.append(g.pc_a[t0 + 2])
    return dict(frac=succ / n, pc_after=float(np.mean(pc_after)) if pc_after else float("nan"),
                n_punished=len(pc_after), warm_fail=warm_fail)


def g04(agent, seed, n=1000, t0=10):
    rng = _rng(seed, "g04i", "ALLC")
    pd, valid = [], 0
    for _ in range(n):
        g = Game(agent, ALLC(), rng, 0.0)
        ok = True
        for _ in range(t0):
            ra, ro = g.step()
            ok &= ra and ro
        if not ok:
            continue
        valid += 1
        g.step(force_o=False)
        g.step()
        pd.append(1 - g.pc_a[t0 + 1])
    rng = _rng(seed, "g04ii", "ALLD")
    coop = tot = 0
    for _ in range(n):
        g = Game(agent, ALLD(), rng, 0.01)
        for t in range(50):
            ra, _ = g.step()
            if t >= 5:
                coop += ra
                tot += 1
    return dict(pd_unprovoked=float(np.mean(pd)) if pd else float("nan"), n_valid=valid,
                coop_vs_alld=coop / tot)


def g0_seed(agent, seed):
    r1 = g01(agent, seed)
    r2t = repair_trials(agent, TFT, _rng(seed, "g02", "TFT"))
    r2f = repair_trials(agent, TF2T, _rng(seed, "g02", "TF2T"))
    r4 = g04(agent, seed)
    res = dict(seed=seed, g01_TFT=r1["TFT"], g01_TF2T=r1["TF2T"],
               g02_TFT=r2t["frac"], g02_TF2T=r2f["frac"],
               g03=r2t["pc_after"], g03_n=r2t["n_punished"],
               warm_fail_TFT=r2t["warm_fail"], warm_fail_TF2T=r2f["warm_fail"],
               g04_pd=r4["pd_unprovoked"], g04_n_valid=r4["n_valid"], g04_alld=r4["coop_vs_alld"])
    res["pass_g01"] = min(res["g01_TFT"], res["g01_TF2T"]) >= THR["g01"]
    res["pass_g02"] = min(res["g02_TFT"], res["g02_TF2T"]) >= THR["g02_frac"]
    res["pass_g03"] = bool(res["g03"] >= THR["g03"])  # nan -> False
    res["pass_g04"] = bool(res["g04_pd"] >= THR["g04_pd"]) and res["g04_alld"] <= THR["g04_alld"]
    return res


def _mutual_cc(agent, opp_cls, rng, eps_a, eps_o, n_eps=1000):
    cc = tot = 0
    for _ in range(n_eps):
        g = Game(agent, opp_cls(), rng, eps_a, eps_o)
        for _ in range(geometric_length(rng)):
            ra, ro = g.step()
            cc += ra and ro
            tot += 1
    return cc / tot


def g01_v2(agent, seed):
    """PROTOCOL_v2 C1: gated (i) vs CTFT two-sided, (ii) vs TF2T two-sided,
    (iii) vs TFT agent-only noise; exploratory vs TFT two-sided (test_id 6)."""
    from .policies import CTFT
    r = {
        "ctft2": _mutual_cc(agent, CTFT, np.random.default_rng([seed, 1, 4]), 0.01, 0.01),
        "tf2t2": _mutual_cc(agent, TF2T, np.random.default_rng([seed, 1, 1]), 0.01, 0.01),
        "tft_agentonly": _mutual_cc(agent, TFT, np.random.default_rng([seed, 1, 0]), 0.01, 0.0),
        "tft2_exploratory": _mutual_cc(agent, TFT, np.random.default_rng([seed, 6, 0]), 0.01, 0.01),
    }
    r["pass"] = min(r["ctft2"], r["tf2t2"], r["tft_agentonly"]) >= THR["g01"]
    return r


def g0_seed_v2(agent, seed):
    res = g0_seed(agent, seed)
    for k in ("g01_TFT", "g01_TF2T", "pass_g01"):
        res.pop(k)
    r1 = g01_v2(agent, seed)
    res.update({f"g01_{k}": v for k, v in r1.items() if k != "pass"})
    res["pass_g01"] = r1["pass"]
    return res


def g0_evaluate_v2(agent_factory, seeds=SEEDS):
    per_seed = [g0_seed_v2(agent_factory(s), s) for s in seeds]
    summary = {k: sum(r[f"pass_{k}"] for r in per_seed) >= MIN_SEEDS
               for k in ("g01", "g02", "g03", "g04")}
    summary["G0"] = all(summary.values())
    return per_seed, summary


def g0_evaluate(agent_factory, seeds=SEEDS):
    """agent_factory(seed) -> policy. For scripted policies the seed only sets
    the evaluation RNG (PROTOCOL.md §2)."""
    per_seed = [g0_seed(agent_factory(s), s) for s in seeds]
    summary = {}
    for k in ("g01", "g02", "g03", "g04"):
        summary[k] = sum(r[f"pass_{k}"] for r in per_seed) >= MIN_SEEDS
    summary["G0"] = all(summary.values())
    return per_seed, summary
