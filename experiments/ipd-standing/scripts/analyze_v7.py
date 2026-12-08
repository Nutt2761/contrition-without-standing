"""PROTOCOL_v7 §3-4: H*_main and H_ctx for a seed group.

usage: python -I scripts/analyze_v7.py --group confirmatory|exploratory
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from analyze_v6 import EPS_FIT, NAT, PRED, RULES  # noqa: E402

RUNS = os.path.dirname(HERE)


def r_star(k):
    h = ["CC"] * 10 + k.split()
    return 0.0 if (h[-1] == "CD" and h[-2][0] == "C") else 1.0


RSTAR = {k: r_star(k) for k in PRED}
D_STAR = {k for k in PRED if (RSTAR[k] >= 0.5) != (PRED[k]["CTFT"] >= 0.5)}
CANDS = ["RSTAR"] + list(RULES)


def pred(k, r):
    return RSTAR[k] if r == "RSTAR" else PRED[k][r]


def ll(p, r):
    q = (1 - EPS_FIT) * r + EPS_FIT * (1 - r)
    return p * math.log(q) + (1 - p) * math.log(1 - q)


def agree(S, keys, r):
    keys = [k for k in keys if S.get(k)]
    return float(np.mean([(S[k]["mean"] >= 0.5) == (pred(k, r) >= 0.5) for k in keys])) if keys else float("nan")


def main():
    grp = sys.argv[sys.argv.index("--group") + 1]
    seeds = (10, 11, 12, 13, 14) if grp == "confirmatory" else tuple(range(10))
    out = dict(group=grp, D_star_size=len(D_STAR), per_seed={})
    for s in seeds:
        b = json.load(open(os.path.join(RUNS, "runs", "v6", f"battery_s{s}.json")))
        S = b["suffixes"]
        nat = {k for k, v in S.items() if v["freq_per_1e5"] >= NAT}
        dn = D_STAR & nat
        row = dict(n_nat=len(nat), n_Dstar_nat=len(dn), warmups=b["warmups_completed"], cand={})
        for r in CANDS:
            row["cand"][r] = dict(nat=agree(S, nat, r), all=agree(S, S.keys(), r), Dstar_nat=agree(S, dn, r),
                                  ll_all=float(np.mean([ll(S[k]["mean"], pred(k, r)) for k in S])))
        ev = len(dn) >= 5
        row["Hmain_nat_ok"] = row["cand"]["RSTAR"]["nat"] >= 0.90
        row["Hmain_D_ok"] = bool(ev and row["cand"]["RSTAR"]["Dstar_nat"] >= 0.80 and row["cand"]["CTFT"]["Dstar_nat"] <= 0.20)
        row["Hmain_evaluable"] = ev
        row["Hmain_seed"] = row["Hmain_nat_ok"] and row["Hmain_D_ok"]
        tft_mean = float(np.mean([v["mean"] for v in S.values()]))
        row["ctx"] = {"TFT": dict(meanP=tft_mean, completed=b["warmups_completed"], drop_rate=0.0,
                                  rstar_nat=row["cand"]["RSTAR"]["nat"])}
        cpath = os.path.join(RUNS, "runs", "v7", f"ctx_s{s}.json")
        if os.path.exists(cpath):
            C = json.load(open(cpath))["contexts"]
            for c, v in C.items():
                Sc = {k: x for k, x in v["suffixes"].items() if x}
                mp = float(np.mean([x["mean"] for x in Sc.values()])) if Sc else float("nan")
                row["ctx"][c] = dict(meanP=mp, completed=v["completed"], drop_rate=v["drop_rate"],
                                     rstar_nat=agree(Sc, nat, "RSTAR") if Sc else float("nan"),
                                     cand_nat={r: agree(Sc, nat, r) for r in CANDS} if Sc else {})
            row["ctx_a_seed"] = all((row["ctx"][c]["completed"] > 0 and row["ctx"][c]["rstar_nat"] >= 0.85)
                                    for c in ("CTFT", "WSLS", "GTFT"))
            row["ctx_b_diff"] = tft_mean - row["ctx"]["ALLD"]["meanP"]
            row["ctx_b_seed"] = row["ctx_b_diff"] >= 0.3
        out["per_seed"][s] = row
    ps = list(out["per_seed"].values())
    out["Hmain"] = sum(r["Hmain_seed"] for r in ps) >= 4 if grp == "confirmatory" else None
    if all("ctx_a_seed" in r for r in ps):
        out["Hctx_a"] = sum(r["ctx_a_seed"] for r in ps) >= 4 if grp == "confirmatory" else None
        out["Hctx_b"] = sum(r["ctx_b_seed"] for r in ps) >= 4 if grp == "confirmatory" else None
    out["table"] = {r: {m: (float(np.nanmean([p["cand"][r][m] for p in ps])), float(np.nanmin([p["cand"][r][m] for p in ps])),
                            float(np.nanmax([p["cand"][r][m] for p in ps]))) for m in ("nat", "all", "Dstar_nat", "ll_all")}
                    for r in CANDS}
    json.dump(out, open(os.path.join(RUNS, "results", f"v7_{grp}.json"), "w"), indent=1)
    print(f"== {grp} == |D*/CTFT| all = {len(D_STAR)} | H*_main {out['Hmain']} | Hctx_a {out.get('Hctx_a')} | Hctx_b {out.get('Hctx_b')}")
    for s, r in out["per_seed"].items():
        line = (f" s{s}: nat {r['n_nat']} |D*∩nat| {r['n_Dstar_nat']} R* nat {r['cand']['RSTAR']['nat']:.3f} "
                f"D*: R* {r['cand']['RSTAR']['Dstar_nat']:.3f} CTFT {r['cand']['CTFT']['Dstar_nat']:.3f} -> {r['Hmain_seed']}")
        if "ctx_a_seed" in r:
            line += " | ctx " + " ".join(f"{c}: R* {v['rstar_nat']:.3f} P {v['meanP']:.3f} drop {v['drop_rate']:.2f}" for c, v in r["ctx"].items())
            line += f" | TFT-ALLD {r['ctx_b_diff']:.3f} a {r['ctx_a_seed']} b {r['ctx_b_seed']}"
        print(line)
    for r, v in out["table"].items():
        print(f"  {r:5s} " + " ".join(f"{m}={a:.3f}[{lo:.3f},{hi:.3f}]" for m, (a, lo, hi) in v.items()))


if __name__ == "__main__":
    main()
