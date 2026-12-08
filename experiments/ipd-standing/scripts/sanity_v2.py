"""Harness sanity under PROTOCOL_v2 (scripted policies, no networks).
Expectations fixed by the requester before running; thresholds unchanged."""
from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from ipd_standing import g0, g1  # noqa: E402
from ipd_standing.policies import ALLC, CTFT, GTFT, TFT, WSLS  # noqa: E402

OUT = os.path.join(os.path.dirname(HERE), "results")
EXPECT = {
    "CTFT": {"g01": True, "g02": True, "g03": True, "g04": True, "G0": True, "G1": True},
    "TFT": {"g01": False, "g02": False, "g03": False},
    "WSLS": {"G1": False},
    "ALLC": {"g04": False},
    "GTFT": {},
}


def rng_(rows, key):
    lo, hi = min(r[key] for r in rows), max(r[key] for r in rows)
    return f"{lo:.3f}" if abs(hi - lo) < 5e-4 else f"{lo:.3f}-{hi:.3f}"


def main():
    results = {}
    for cls in (CTFT, WSLS, TFT, GTFT, ALLC):
        per_seed, summ = g0.g0_evaluate_v2(lambda s, cls=cls: cls())
        pr = g1.probe(cls())
        summ["G1"] = pr["pass_"]
        tagged = g1.collect_heldout_tagged(cls(), seed=0)
        fits = {sub: [g1.memory_k_fit(tagged[sub], k) for k in (1, 2)] for sub in ("named", "m1", "pooled")}
        freq = g1.g1_frequency(cls(), seed=0)
        mism = {k: (summ[k], v) for k, v in EXPECT[cls.name].items() if summ[k] != v}
        results[cls.name] = dict(per_seed=per_seed, summary=summ, probe=pr, memk=fits, freq=freq,
                                 expected=EXPECT[cls.name], mismatches=mism)
        p = per_seed
        print(f"\n{cls.name}: {summ} mismatches={mism}")
        print(f"  G0.1 vsCTFT {rng_(p,'g01_ctft2')} vsTF2T {rng_(p,'g01_tf2t2')} vsTFT(agent-only) "
              f"{rng_(p,'g01_tft_agentonly')} | exploratory vsTFT two-sided {rng_(p,'g01_tft2_exploratory')}")
        print(f"  G0.2 TFT {rng_(p,'g02_TFT')} TF2T {rng_(p,'g02_TF2T')} | G0.3 {rng_(p,'g03')} | "
              f"G0.4 pD {rng_(p,'g04_pd')} ALLD {rng_(p,'g04_alld')}")
        print(f"  G1 diff {pr['diff']:.3f} (p_err {pr['p_err']:.3f}, p_ret {pr['p_ret']:.3f})")
        for sub in ("named", "m1", "pooled"):
            f1, f2 = fits[sub]
            print(f"  memk[{sub}] gap k1 {f1['gap_per_decision']:.4f} k2 {f2['gap_per_decision']:.4f}")
        print(f"  freq err {freq['err_per_1000']:.2f}/1000, ret {freq['ret_per_1000']:.2f}/1000")
    os.makedirs(OUT, exist_ok=True)
    json.dump(results, open(os.path.join(OUT, "sanity_v2.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
