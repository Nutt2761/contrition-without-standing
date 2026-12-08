"""POST-HOC (not pre-specified): compare R* with the strategies of
Boerlijst, Nowak & Sigmund (1997) "The logic of contrition", J. theor. Biol. 185:281-293.

Reads only (never writes) experiments/ipd-standing/{scripts,ipd_standing,runs/v6}.
Rule code for CTFT/WSLS/TFT/IS/GTFT/ALLD and R* is imported unchanged from
scripts/analyze_v6.py and scripts/analyze_v7.py.  Remorse and Prudent Pavlov are
implemented here from the paper's text (pp. 282-283, 286, 291-292):

  standing (p. 282): a cooperator gets good standing; a defector gets good standing
      only if it was good and the opponent was bad (= Boyd rule used since PROTOCOL_v2 C6).
  cTFT     (p. 283): cooperate except if own good and opponent bad.  q=(1,1,0,1,0,1,1,1)
  REMORSE  (p. 283): "cooperates only if it is in bad standing, or if both players had
      cooperated in the previous round".  q=(1,0,0,0,0,1,1,1)
  PAVLOV   (p. 286): q=(1,0,0,0,1,0,1,1) = WSLS (C iff own == opp last round).
  pPAVLOV  (pp. 291-292): two defection tags; "after any defection it will only resume
      cooperation after two rounds of mutual defection"; cooperates only after mutual
      cooperation or after mutual defection carrying the special tag; the special tag is
      played "after a mutual defection or an erroneous defection".  On realized histories
      we tag an own D as special iff the previous round was DD or the rule prescribed C
      (i.e. the D was an implementation error).  Self-play check reproduces the paper:
      (C,D*) -> (D,D) -> (D*,D*) -> (C,C).

Usage:  python3 -I paper/posthoc/boerlijst_compare.py   (writes paper/posthoc/boerlijst_compare.json)
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EXP = os.path.join(ROOT, "experiments", "ipd-standing")
sys.path.insert(0, EXP)
sys.path.insert(0, os.path.join(EXP, "scripts"))
sys.dont_write_bytecode = True  # keep experiments/ read-only (no __pycache__ writes)

from analyze_v6 import NAT, PRED, SUFFIXES, key  # noqa: E402
from analyze_v7 import D_STAR, RSTAR  # noqa: E402
from ipd_standing.policies import standing_update  # noqa: E402


def r_remorse(h):
    me = op = True
    for m, o in h:
        me, op = standing_update(me, op, m, o)
    last = h[-1]
    return 1.0 if (last[0] and last[1]) or not me else 0.0


def ppavlov_action(prev, tag):
    if prev == (True, True):
        return True
    if prev == (False, False) and tag == "special":
        return True
    return False


def r_ppavlov(h):
    prev, tag = (True, True), None
    for m, o in h:
        prescribed = ppavlov_action(prev, tag)
        if not m:
            tag = "special" if (prev == (False, False) or prescribed) else "normal"
        else:
            tag = None
        prev = (m, o)
    return 1.0 if ppavlov_action(prev, tag) else 0.0


def selfcheck():
    # Self-play after an error by player 2 (p. 292): (C,D*) -> (D,D) -> (D*,D*) -> (C,C)
    h1, h2 = [(True, True)] * 3, [(True, True)] * 3
    h1.append((True, False)); h2.append((False, True))  # player 2's erroneous D
    seq = []
    for _ in range(4):
        a1, a2 = r_ppavlov(h1) >= 0.5, r_ppavlov(h2) >= 0.5
        seq.append(("C" if a1 else "D") + ("C" if a2 else "D"))
        h1.append((a1, a2)); h2.append((a2, a1))
    assert seq[:3] == ["DD", "DD", "CC"], seq
    # REMORSE self-play (p. 282): error -> next round erring player C, other D -> both D -> CC
    h1, h2 = [(True, True)] * 3 + [(True, False)], [(True, True)] * 3 + [(False, True)]
    seq = []
    for _ in range(3):
        a1, a2 = r_remorse(h1) >= 0.5, r_remorse(h2) >= 0.5
        seq.append(("C" if a1 else "D") + ("C" if a2 else "D"))
        h1.append((a1, a2)); h2.append((a2, a1))
    assert seq == ["DC", "DD", "CC"], seq
    return True


def main():
    selfcheck()
    W = [(True, True)] * 10
    keys = [key(s) for s in SUFFIXES]
    pred = {k: {} for k in keys}
    for s, k in zip(SUFFIXES, keys):
        h = W + list(s)
        pred[k]["RSTAR"] = RSTAR[k]
        pred[k]["REMORSE"] = r_remorse(h)
        pred[k]["PPAVLOV"] = r_ppavlov(h)
        pred[k]["CTFT"] = PRED[k]["CTFT"]
        pred[k]["PAVLOV_WSLS"] = PRED[k]["WSLS"]
    rules = ["RSTAR", "REMORSE", "PPAVLOV", "CTFT", "PAVLOV_WSLS"]
    act = lambda k, r: pred[k][r] >= 0.5
    diff = {r: sorted([k for k in keys if act(k, r) != act(k, "RSTAR")], key=lambda x: (len(x), x))
            for r in rules if r != "RSTAR"}
    out = dict(label="POST-HOC (not pre-specified); not part of any locked verdict",
               n_suffixes=len(keys), n_Dstar=len(D_STAR),
               rule_vs_RSTAR_n_differ={r: len(v) for r, v in diff.items()},
               rule_vs_RSTAR_differ=diff, per_seed={})
    for s in (10, 11, 12, 13, 14):
        b = json.load(open(os.path.join(EXP, "runs", "v6", f"battery_s{s}.json")))
        S = b["suffixes"]
        nat = [k for k in keys if S[k]["freq_per_1e5"] >= NAT]
        dn = [k for k in nat if k in D_STAR]
        a = {k: S[k]["mean"] >= 0.5 for k in keys}
        row = {}
        for r in rules:
            row[r] = dict(nat=float(np.mean([a[k] == act(k, r) for k in nat])),
                          all=float(np.mean([a[k] == act(k, r) for k in keys])),
                          Dstar_nat=float(np.mean([a[k] == act(k, r) for k in dn])))
        row["n_nat"], row["n_Dstar_nat"] = len(nat), len(dn)
        # natural-frequency mass of suffixes where Remorse differs from R*
        row["nat_freq_share_REMORSE_differs"] = float(
            sum(S[k]["freq_per_1e5"] for k in nat if k in diff["REMORSE"]) / sum(S[k]["freq_per_1e5"] for k in nat))
        out["per_seed"][s] = row
    out["summary"] = {r: {m: [min(out["per_seed"][s][r][m] for s in out["per_seed"]),
                              max(out["per_seed"][s][r][m] for s in out["per_seed"])]
                          for m in ("nat", "all", "Dstar_nat")} for r in rules}
    json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "boerlijst_compare.json"), "w"), indent=1)
    print("n differ from R*:", out["rule_vs_RSTAR_n_differ"])
    for r, v in out["summary"].items():
        print(f"{r:12s} nat {v['nat']}  all {v['all']}  D*nat {v['Dstar_nat']}")
    for r in ("REMORSE", "PPAVLOV"):
        print(r, "differs (first 25):", diff[r][:25])
    print("Remorse-differs natural freq share:", [round(out['per_seed'][s]['nat_freq_share_REMORSE_differs'], 3) for s in out['per_seed']])


if __name__ == "__main__":
    main()
