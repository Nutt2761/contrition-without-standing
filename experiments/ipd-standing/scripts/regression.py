"""Regression: reproduce REPORT.md B2 (recovery) and B3 (tournament) with the
new act(history) harness. Tolerance (PROTOCOL.md §7): deterministic exact;
stochastic |new-old| <= 3*sqrt(se_old^2 + se_new^2)."""
from __future__ import annotations

import csv
import itertools
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from ipd_standing.env import Game, payoff, recovery_time  # noqa: E402
from ipd_standing.policies import ALLC, ALLD, CTFT, CTFT_v1, GTFT, TFT, WSLS, R  # noqa: E402

# --rule v1 (default): CTFT with the v1 standing rule, as used to produce REPORT.md
# --rule v2: PROTOCOL_v2 C6 rule; differences vs REPORT.md are expected and listed
RULE = sys.argv[sys.argv.index("--rule") + 1] if "--rule" in sys.argv else "v1"
CTFT_X = CTFT_v1 if RULE == "v1" else CTFT
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
OLD = os.path.join(ROOT, "research-records", "pre_g0_closure_2026-11-22", "results")
OUT = os.path.join(os.path.dirname(HERE), "results")
CORE = [TFT, GTFT, WSLS, CTFT_X]
ALL = CORE + [ALLC, ALLD]


def mse(x):
    x = np.asarray([v for v in x if not math.isnan(v)], float)
    if len(x) == 0:
        return float("nan"), float("nan")
    return float(x.mean()), float(x.std(ddof=1) / math.sqrt(len(x))) if len(x) > 1 else 0.0


def b2_pair(c1, c2, t0=5, window=20, long_h=400, n_stoch=10_000):
    stoch = c1 is GTFT or c2 is GTFT
    n = n_stoch if stoch else 1
    rng = np.random.default_rng(0)
    recs, l1s, l2s = [], [], []
    for _ in range(n):
        g = Game(c1(), c2(), rng, 0.0)
        for t in range(t0 + window):
            g.step(flip_a=(t == t0))
        rec = recovery_time(g.ha, t0)
        while rec is None and len(g.ha) < t0 + long_h + 2:
            g.step()
            rec = recovery_time(g.ha, t0)
        h = g.ha[t0:t0 + window]
        l1s.append(window * R - sum(payoff(a, b) for a, b in h))
        l2s.append(window * R - sum(payoff(b, a) for a, b in h))
        recs.append(float("nan") if rec is None else rec)
    return stoch, mse(recs), mse(l1s), mse(l2s)


def close(new, se_new, old, se_old):
    if math.isnan(new) and math.isnan(old):
        return True
    if math.isnan(new) or math.isnan(old):
        return False
    return abs(new - old) <= 3 * math.sqrt(se_new ** 2 + se_old ** 2) + 1e-9


def main():
    rows = []
    old2 = {(r["p1"], r["p2"]): r for r in csv.DictReader(open(os.path.join(OLD, "b2_recovery.csv")))}
    for c1, c2 in itertools.product(CORE, CORE):
        stoch, (rm, rs), (l1, s1), (l2, s2) = b2_pair(c1, c2)
        o = old2[(c1.name, c2.name)]
        f = lambda k: float(o[k])
        for q, new, se, old, se_old in (("rec", rm, rs, f("rec_mean"), f("rec_ci") / 1.96),
                                        ("loss1", l1, s1, f("loss1"), f("loss1_ci") / 1.96),
                                        ("loss2", l2, s2, f("loss2"), f("loss2_ci") / 1.96)):
            se_old = 0.0 if math.isnan(se_old) else se_old
            ok = (new == old or (math.isnan(new) and math.isnan(old))) if not stoch else close(new, se, old, se_old)
            rows.append(dict(table="B2", cell=f"{c1.name}-{c2.name}", quantity=q,
                             old=old, new=new, se_new=se, match=ok))
    old3 = {(float(r["e"]), r["p1"], r["p2"]): r for r in csv.DictReader(open(os.path.join(OLD, "b3_tournament.csv")))}
    for e in (0.01, 0.05):
        for c1, c2 in itertools.product(ALL, ALL):
            rng = np.random.default_rng(0)
            pays, coops = [], []
            for _ in range(1000):
                g = Game(c1(), c2(), rng, e)
                for _ in range(200):
                    g.step()
                pays.append(np.mean([payoff(a, b) for a, b in g.ha]))
                coops.append(np.mean([(a + b) / 2 for a, b in g.ha]))
            (pm, ps), (cm, cs) = mse(pays), mse(coops)
            o = old3[(e, c1.name, c2.name)]
            rows.append(dict(table="B3", cell=f"e={e} {c1.name}-{c2.name}", quantity="pay1",
                             old=float(o["pay1"]), new=pm, se_new=ps,
                             match=close(pm, ps, float(o["pay1"]), float(o["pay1_ci"]) / 1.96)))
            rows.append(dict(table="B3", cell=f"e={e} {c1.name}-{c2.name}", quantity="coop",
                             old=float(o["coop"]), new=cm, se_new=cs,
                             match=close(cm, cs, float(o["coop"]), cs)))
    os.makedirs(OUT, exist_ok=True)
    json.dump(rows, open(os.path.join(OUT, f"regression_rule{RULE}.json"), "w"), indent=1, default=float)
    nb2 = [r for r in rows if r["table"] == "B2"]
    nb3 = [r for r in rows if r["table"] == "B3"]
    print(f"[CTFT rule {RULE}] B2: {sum(r['match'] for r in nb2)}/{len(nb2)} match; "
          f"B3: {sum(r['match'] for r in nb3)}/{len(nb3)} match")
    for r in rows:
        if not r["match"]:
            print("MISMATCH", r)
    for cell in ("CTFT-CTFT", "WSLS-WSLS", "CTFT-TFT", "TFT-TFT", "GTFT-GTFT"):
        r = next(x for x in nb2 if x["cell"] == cell and x["quantity"] == "rec")
        print(f"  B2 rec {cell}: old={r['old']} new={r['new']:.3f} (se {r['se_new']:.3f})")


if __name__ == "__main__":
    main()
