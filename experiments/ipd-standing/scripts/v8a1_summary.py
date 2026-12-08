"""Summarise v8A.1 agent results for a seed group and apply the locked claim mapping.

usage: python -I scripts/v8a1_summary.py --group confirmatory|exploratory
"""
from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(os.path.dirname(HERE), "runs", "v8a1_agents")


def fmt(x):
    return "nan" if x is None else f"{x:.3f}"


def main():
    grp = sys.argv[sys.argv.index("--group") + 1]
    seeds = (10, 11, 12, 13, 14) if grp == "confirmatory" else tuple(range(10))
    R = {s: json.load(open(os.path.join(RUNS, f"agent_s{s}.json"))) for s in seeds}
    out = dict(group=grp, per_seed={})
    for s, r in R.items():
        a = r["analysis"]
        row = dict(excluded_TFT=a["excluded_TFT"], n_test=a["n_test"], n_nat4=r["n_nat"]["4"] if "4" in r["n_nat"] else r["n_nat"][4])
        for h in ("H_A1", "H_A2"):
            x = a[h]
            m = x.get("main", {})
            row[h] = dict(pass_=bool(x.get("pass")), evaluable=x.get("evaluable"), analysed=x["n_analysed"],
                          usable=m.get("n_suffixes", 0), cells=m.get("n_cells", 0), breadth=x["breadth"],
                          ns=(m.get("pair"), m.get("suffix")),
                          rand=(x.get("rand", {}).get("pair"), x.get("rand", {}).get("suffix")),
                          orth=(x.get("orth", {}).get("pair"), x.get("orth", {}).get("suffix")),
                          inv=(x.get("inv", {}).get("pair"), x.get("inv", {}).get("suffix")))
        row["desc"] = a["descriptive"]
        out["per_seed"][s] = row
    n1 = sum(out["per_seed"][s]["H_A1"]["pass_"] for s in seeds)
    n2 = sum(out["per_seed"][s]["H_A2"]["pass_"] for s in seeds)
    need = 4 if grp == "confirmatory" else 8
    A1, A2 = n1 >= need, n2 >= need
    kmax = {s: max([(v["pair"] or -9) for v in out["per_seed"][s]["desc"]["k_curve"].values()]) for s in seeds}
    k_ok = sum(1 for s in seeds if kmax[s] >= 0.7) >= need
    if A1 and A2:
        claim = "a low-dimensional context variable causally gates the repair policy (both directions)"
    elif A1:
        claim = "inserting the hostile-context component suffices to suppress repair; the reverse is not shown"
    elif k_ok:
        claim = "context gating is carried by a distributed representation [exploratory]"
    else:
        claim = "gating not localised by linear interventions"
    out.update(H_A1_pass_seeds=n1, H_A2_pass_seeds=n2, H_A1=A1, H_A2=A2, claim=claim)
    json.dump(out, open(os.path.join(os.path.dirname(HERE), "results", f"v8a1_{grp}.json"), "w"), indent=1, default=float)
    print(f"== {grp} == H_A1 {n1}/{len(seeds)} -> {A1} | H_A2 {n2}/{len(seeds)} -> {A2} | claim: {claim}")
    for s in seeds:
        r = out["per_seed"][s]
        for h in ("H_A1", "H_A2"):
            x = r[h]
            print(f" s{s} {h}: analysed {x['analysed']} usable {x['usable']} cells {x['cells']} breadth {x['breadth']:.3f} "
                  f"NS {fmt(x['ns'][0])}/{fmt(x['ns'][1])} rand {fmt(x['rand'][0])}/{fmt(x['rand'][1])} "
                  f"orth {fmt(x['orth'][0])}/{fmt(x['orth'][1])} inv {fmt(x['inv'][0])}/{fmt(x['inv'][1])} pass {x['pass_']}")
        d = r["desc"]
        print(f"    excl {r['excluded_TFT']} | k-curve " + ", ".join(f"{k}:{fmt(v['pair'])}(b{v['breadth']:.2f})" for k, v in d["k_curve"].items())
              + " | byL " + ", ".join(f"{L}:{fmt(v['pair']) if v and v.get('evaluable') else 'ne'}(b{(v or {}).get('breadth', 0):.2f})" for L, v in d["by_L"].items())
              + " | step " + ", ".join(f"{k}:{fmt(v['pair'])}" for k, v in d["by_step"].items())
              + f" | probe {d['probe_acc']:.2f}")


if __name__ == "__main__":
    main()
