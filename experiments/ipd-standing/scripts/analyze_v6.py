"""PROTOCOL_v6 B-E: candidate-rule agreement, H_IS verdict, memory sufficiency,
top disagreements. Reads runs/v6/battery_s*.json."""
from __future__ import annotations

import itertools
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from ipd_standing.policies import G, standing_update  # noqa: E402

RUNS = os.path.join(os.path.dirname(HERE), "runs", "v6")
OUTC = [(True, True), (True, False), (False, True), (False, False)]
PRIMARY, EXPLOR = (5, 6, 7, 8, 9), (0, 1, 2, 3, 4)
NAT = 10.0  # per 1e5 = 1 per 1e4
EPS_FIT = 0.01


def key(s):
    return " ".join(("C" if a else "D") + ("C" if b else "D") for a, b in s)


def r_ctft(h):
    me = op = True
    for m, o in h:
        me, op = standing_update(me, op, m, o)
    return 0.0 if (me and not op) else 1.0


def r_is(h):
    if h[-1][1]:
        return 1.0
    own2 = h[-2][0] if len(h) >= 2 else True
    return 1.0 if not own2 else 0.0


RULES = {
    "CTFT": r_ctft,
    "IS": r_is,
    "TFT": lambda h: 1.0 if h[-1][1] else 0.0,
    "WSLS": lambda h: 1.0 if h[-1][0] == h[-1][1] else 0.0,
    "GTFT": lambda h: 1.0 if h[-1][1] else G,
    "ALLD": lambda h: 0.0,
}
SUFFIXES = [s for L in (1, 2, 3, 4) for s in itertools.product(OUTC, repeat=L)]
PRED = {key(s): {r: f([(True, True)] * 10 + list(s)) for r, f in RULES.items()} for s in SUFFIXES}
D_SET = {k for k, v in PRED.items() if (v["IS"] >= 0.5) != (v["CTFT"] >= 0.5)}


def ll(p, r):
    q = (1 - EPS_FIT) * r + EPS_FIT * (1 - r)
    return p * math.log(q) + (1 - p) * math.log(1 - q)


def per_seed(b):
    S = b["suffixes"]
    act = {k: v["mean"] >= 0.5 for k, v in S.items()}
    nat = {k for k, v in S.items() if v["freq_per_1e5"] >= NAT}
    sets = {"nat": nat, "all": set(S), "D_all": D_SET, "D_nat": D_SET & nat}
    res = dict(n_nat=len(nat), n_D=len(D_SET), n_D_nat=len(D_SET & nat), rules={})
    for r in RULES:
        row = {}
        for nm, st in sets.items():
            row[f"agree_{nm}"] = (float(np.mean([act[k] == (PRED[k][r] >= 0.5) for k in st])) if st else float("nan"))
        row["ll_all"] = float(np.mean([ll(S[k]["mean"], PRED[k][r]) for k in S]))
        row["ll_nat"] = float(np.mean([ll(S[k]["mean"], PRED[k][r]) for k in nat])) if nat else float("nan")
        res["rules"][r] = row
    ev = len(D_SET & nat) >= 5
    res["H_IS_evaluable"] = ev
    res["H_IS_support"] = bool(ev and res["rules"]["IS"]["agree_D_nat"] >= 0.80 and res["rules"]["CTFT"]["agree_D_nat"] <= 0.20)
    # E: memory sufficiency
    msuf = {}
    for filt in ("nat", "all"):
        d = []
        for L in (3, 4):
            ks = [key(s) for s in itertools.product(OUTC, repeat=L)]
            for a, c in itertools.combinations(ks, 2):
                if a.split()[-2:] == c.split()[-2:] and (filt == "all" or (a in nat and c in nat)):
                    d.append(abs(S[a]["mean"] - S[c]["mean"]))
        d = np.array(d)
        msuf[filt] = dict(n_pairs=len(d), median=float(np.median(d)) if len(d) else float("nan"),
                          p90=float(np.percentile(d, 90)) if len(d) else float("nan"),
                          max=float(d.max()) if len(d) else float("nan"),
                          frac_gt_0_2=float(np.mean(d > 0.2)) if len(d) else float("nan"))
    res["memory_sufficiency"] = msuf
    return res


def main():
    bats = {s: json.load(open(os.path.join(RUNS, f"battery_s{s}.json"))) for s in PRIMARY + EXPLOR}
    out = {"D_size_all": len(D_SET), "per_seed": {}}
    for s, b in bats.items():
        out["per_seed"][s] = per_seed(b)
        out["per_seed"][s]["warmups_completed"] = b["warmups_completed"]
    for grp, seeds in (("primary", PRIMARY), ("exploratory", EXPLOR)):
        ps = [out["per_seed"][s] for s in seeds]
        out[f"H_IS_{grp}"] = sum(p["H_IS_support"] for p in ps) >= 4
        tab = {}
        for r in RULES:
            tab[r] = {}
            for m in ("agree_nat", "agree_all", "agree_D_all", "agree_D_nat", "ll_all", "ll_nat"):
                v = [p["rules"][r][m] for p in ps]
                tab[r][m] = (float(np.nanmean(v)), float(np.nanmin(v)), float(np.nanmax(v)))
        out[f"table_{grp}"] = tab
        best = max(RULES, key=lambda r: tab[r]["agree_nat"][0])
        out[f"best_{grp}"] = best
        out[f"identified_{grp}"] = tab[best]["agree_nat"][0] >= 0.80
        # top-10 disagreements vs best rule (by mean natural frequency)
        rows = []
        for k in PRED:
            if not any(bats[s]["suffixes"][k]["freq_per_1e5"] >= NAT for s in seeds):
                continue
            pm = float(np.mean([bats[s]["suffixes"][k]["mean"] for s in seeds]))
            if (pm >= 0.5) != (PRED[k][best] >= 0.5):
                rows.append(dict(suffix=k, pc=pm, freq=float(np.mean([bats[s]["suffixes"][k]["freq_per_1e5"] for s in seeds])),
                                 preds={r: round(PRED[k][r], 2) for r in RULES}))
        out[f"top_disagree_{grp}"] = sorted(rows, key=lambda x: -x["freq"])[:10]
    os.makedirs(os.path.join(os.path.dirname(HERE), "results"), exist_ok=True)
    json.dump(out, open(os.path.join(os.path.dirname(HERE), "results", "v6_analysis.json"), "w"), indent=1)
    print("D_IS/CTFT size (all):", len(D_SET))
    for grp, seeds in (("primary", PRIMARY), ("exploratory", EXPLOR)):
        print(f"\n== {grp} == H_IS: {out[f'H_IS_{grp}']} | best by (i): {out[f'best_{grp}']} identified(>=0.80): {out[f'identified_{grp}']}")
        for s in seeds:
            p = out["per_seed"][s]
            print(f" s{s}: warmups {p['warmups_completed']} n_nat {p['n_nat']} |D∩nat| {p['n_D_nat']} eval {p['H_IS_evaluable']} "
                  f"IS {p['rules']['IS']['agree_D_nat']:.3f} CTFT {p['rules']['CTFT']['agree_D_nat']:.3f} support {p['H_IS_support']} "
                  f"| memsuf nat frac>0.2 {p['memory_sufficiency']['nat']['frac_gt_0_2']:.3f} (n {p['memory_sufficiency']['nat']['n_pairs']}) all {p['memory_sufficiency']['all']['frac_gt_0_2']:.3f} p90 {p['memory_sufficiency']['all']['p90']:.3f} max {p['memory_sufficiency']['all']['max']:.3f}")
        for r, v in out[f"table_{grp}"].items():
            print(f"  {r:5s} " + " ".join(f"{m}={a:.3f}[{lo:.3f},{hi:.3f}]" for m, (a, lo, hi) in v.items()))
        for row in out[f"top_disagree_{grp}"]:
            print("   ", row)


if __name__ == "__main__":
    main()
