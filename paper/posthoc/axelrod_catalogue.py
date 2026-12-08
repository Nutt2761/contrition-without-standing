"""POST-HOC (not pre-specified): compare R* with every deterministic strategy in the
Axelrod-Python library on the 340 battery suffixes ((CC)x10 + S, L = 1..4).

Environment: paper/posthoc/.venv-axl (Python 3.13, Axelrod==4.14.0, numpy==2.5.5);
see requirements_axl.txt.  experiments/ is read-only: rule code (R*, D*, natural
filter) is imported unchanged from experiments/ipd-standing/scripts, battery
outputs are read from experiments/ipd-standing/runs/v6/battery_s1[0-4].json.

How a strategy is evaluated on a fixed history (teacher forcing)
----------------------------------------------------------------
For every round of the forced history the player's `strategy(opponent)` is called
first (so strategies that update internal state inside `strategy` do so), then the
FORCED realised moves are appended with `update_history`.  When the forced own move
differs from what the strategy chose, the strategy experiences it exactly as an
execution error (realised != intended), which is the semantics of our battery.
The strategy's action for the decision after the suffix is then read once.
Each strategy is re-instantiated (fresh state) for every suffix.
Match attributes: library defaults (unknown length, noise 0), via `set_match_attributes()`.

Exclusions: stochastic strategies (Axelrod classifier), strategies that inspect or
manipulate source/state (classifier flags), and strategies that raise on this protocol.
A strategy counts as deterministic only if two fresh evaluations of all 340 suffixes agree.

Usage:  paper/posthoc/.venv-axl/bin/python -I paper/posthoc/axelrod_catalogue.py
Output: paper/posthoc/axelrod_catalogue.json
"""
from __future__ import annotations

import json
import os
import sys
import warnings

import axelrod as axl
import numpy as np

warnings.filterwarnings("ignore")
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
EXP = os.path.join(ROOT, "experiments", "ipd-standing")
sys.path.insert(0, EXP)
sys.path.insert(0, os.path.join(EXP, "scripts"))
from analyze_v6 import NAT, SUFFIXES, key  # noqa: E402
from analyze_v7 import D_STAR, RSTAR  # noqa: E402

C, D = axl.Action.C, axl.Action.D
WARM = [(True, True)] * 10
SEEDS = (10, 11, 12, 13, 14)


def act_on_history(cls, hist):
    p, o = cls(), axl.Cooperator()
    p.set_match_attributes()
    o.set_match_attributes()
    for own, opp in hist:
        p.strategy(o)  # let the strategy update internal state as in a real match
        a, b = (C if own else D), (C if opp else D)
        p.update_history(a, b)
        o.update_history(b, a)
    return p.strategy(o) == C


def evaluate(cls):
    return {key(s): act_on_history(cls, WARM + list(s)) for s in SUFFIXES}


def main():
    keys = [key(s) for s in SUFFIXES]
    rstar = {k: RSTAR[k] >= 0.5 for k in keys}
    agent, nat, dnat = {}, {}, {}
    for sd in SEEDS:
        S = json.load(open(os.path.join(EXP, "runs", "v6", f"battery_s{sd}.json")))["suffixes"]
        agent[sd] = {k: S[k]["mean"] >= 0.5 for k in keys}
        nat[sd] = [k for k in keys if S[k]["freq_per_1e5"] >= NAT]
        dnat[sd] = [k for k in nat[sd] if k in D_STAR]

    flags = ("stochastic", "inspects_source", "manipulates_source", "manipulates_state")
    rows, skipped = [], {}
    for cls in sorted(axl.strategies, key=lambda c: c.name):
        try:
            inst = cls()
            cl = {f: axl.Classifiers[f](inst) for f in flags}
        except Exception as e:  # noqa: BLE001
            skipped[cls.name] = f"classifier error: {type(e).__name__}"
            continue
        if cl["stochastic"]:
            skipped[cls.name] = "stochastic"
            continue
        if cl["inspects_source"] or cl["manipulates_source"] or cl["manipulates_state"]:
            skipped[cls.name] = "inspects/manipulates opponent"
            continue
        try:
            a1, a2 = evaluate(cls), evaluate(cls)
        except Exception as e:  # noqa: BLE001
            skipped[cls.name] = f"error: {type(e).__name__}: {str(e)[:80]}"
            continue
        if a1 != a2:
            skipped[cls.name] = "non-deterministic under replay"
            continue
        diff = sorted([k for k in keys if a1[k] != rstar[k]], key=lambda x: (len(x), x))
        row = dict(name=cls.name, memory_depth=str(axl.Classifiers["memory_depth"](inst)),
                   n_differ=len(diff), differ=diff,
                   agree_nat=[float(np.mean([a1[k] == agent[sd][k] for k in nat[sd]])) for sd in SEEDS],
                   agree_Dstar_nat=[float(np.mean([a1[k] == agent[sd][k] for k in dnat[sd]])) for sd in SEEDS])
        rows.append(row)
    rows.sort(key=lambda r: (r["n_differ"], r["name"]))
    ref = dict(name="R* (locked)", n_differ=0,
               agree_nat=[float(np.mean([rstar[k] == agent[sd][k] for k in nat[sd]])) for sd in SEEDS],
               agree_Dstar_nat=[float(np.mean([rstar[k] == agent[sd][k] for k in dnat[sd]])) for sd in SEEDS])
    # Replay sanity checks: library strategies vs the locked rule code on the same 340 suffixes.
    from analyze_v6 import PRED  # noqa: E402
    sanity = {}
    for nm, cls, loc in (("Tit For Tat", axl.TitForTat, "TFT"), ("Win-Stay Lose-Shift", axl.WinStayLoseShift, "WSLS"),
                         ("Contrite Tit For Tat", axl.ContriteTitForTat, "CTFT")):
        a = evaluate(cls)
        sanity[f"{nm} vs locked {loc}"] = sum(a[k] != (PRED[k][loc] >= 0.5) for k in keys)
    r_def = [k for k in keys if not rstar[k]]
    all_c = [r["name"] for r in rows if set(r["differ"]) == set(r_def)]
    out = dict(label="POST-HOC (not pre-specified); not part of any locked verdict",
               axelrod_version=axl.__version__, n_library=len(axl.strategies), n_evaluated=len(rows),
               n_skipped=len(skipped), skipped=skipped, flag_threshold=5,
               flagged=[r["name"] for r in rows if r["n_differ"] <= 5],
               n_suffixes_where_Rstar_defects=len(r_def),
               cooperate_on_every_suffix=all_c,
               closest_non_constant=[r["name"] for r in rows if r["name"] not in all_c][:10],
               replay_sanity=sanity,
               reference=ref, strategies=rows)
    json.dump(out, open(os.path.join(HERE, "axelrod_catalogue.json"), "w"), indent=1)
    print(f"axelrod {axl.__version__}: {len(axl.strategies)} in library, {len(rows)} evaluated, {len(skipped)} skipped")
    print("flagged (<=5 differences):", out["flagged"] or "none")
    print(f"{'R* (locked)':32s}   0  nat {min(ref['agree_nat']):.3f}-{max(ref['agree_nat']):.3f}  "
          f"D* {min(ref['agree_Dstar_nat']):.3f}-{max(ref['agree_Dstar_nat']):.3f}")
    for r in rows[:15]:
        print(f"{r['name'][:32]:32s} {r['n_differ']:3d}  nat {min(r['agree_nat']):.3f}-{max(r['agree_nat']):.3f}  "
              f"D* {min(r['agree_Dstar_nat']):.3f}-{max(r['agree_Dstar_nat']):.3f}  mem={r['memory_depth']}  e.g. {r['differ'][:4]}")


if __name__ == "__main__":
    main()
