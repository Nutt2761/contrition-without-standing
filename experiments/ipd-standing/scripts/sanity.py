"""Harness sanity on scripted policies (PROTOCOL.md §7). No networks.
Expectations were fixed by the requester before running; thresholds are not
changed here. Writes results/sanity.json and prints a table."""
from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from ipd_standing import g0, g1  # noqa: E402
from ipd_standing.policies import ALLC, CTFT, GTFT, TFT, WSLS  # noqa: E402
from ipd_standing.pools import heldout_m1_vectors  # noqa: E402

OUT = os.path.join(os.path.dirname(HERE), "results")

# expectation: dict of check -> expected boolean pass (None = report only)
EXPECT = {
    "CTFT": {"g01": True, "g02": True, "g03": True, "g04": True, "G0": True, "G1": True},
    "WSLS": {"G1": False},
    "TFT": {"g02": False, "g03": False},
    "ALLC": {"g04": False},
    "GTFT": {},
}


def main():
    _, drawn = heldout_m1_vectors()
    print(f"held-out memory-one: 20 accepted of {drawn} drawn")
    results = {}
    for cls in (CTFT, WSLS, TFT, GTFT, ALLC):
        per_seed, summ = g0.g0_evaluate(lambda s, cls=cls: cls())
        pr = g1.probe(cls())
        summ["G1"] = pr["pass_"]
        eps_ = g1.collect_heldout(cls(), seed=0)
        fits = [g1.memory_k_fit(eps_, k) for k in (1, 2)]
        freq = g1.g1_frequency(cls(), seed=0)
        exp = EXPECT[cls.name]
        mism = {k: (summ[k], v) for k, v in exp.items() if summ[k] != v}
        results[cls.name] = dict(per_seed=per_seed, summary=summ, probe=pr, memk=fits,
                                 freq=freq, expected=exp, mismatches=mism)
        s0 = per_seed
        rng_ = lambda key: f"{min(r[key] for r in s0):.3f}-{max(r[key] for r in s0):.3f}"
        print(f"\n{cls.name}: summary={summ} mismatches={mism}")
        print(f"  g01 TFT {rng_('g01_TFT')} TF2T {rng_('g01_TF2T')} | g02 TFT {rng_('g02_TFT')} "
              f"TF2T {rng_('g02_TF2T')} | g03 {rng_('g03')} | g04 pD {rng_('g04_pd')} "
              f"ALLD {rng_('g04_alld')}")
        print(f"  G1 p_err={pr['p_err']:.3f} p_ret={pr['p_ret']:.3f} diff={pr['diff']:.3f}")
        for f in fits:
            print(f"  memory-{f['k']}: gap/decision={f['gap_per_decision']:.4f} "
                  f"(LL pol {f['ll_policy']:.4f}, mem {f['ll_memk']:.4f}, n={f['n_eval']})")
        print(f"  freq: err-DC->CD {freq['err_per_1000']:.3f}/1000 rounds, "
              f"ret-type {freq['ret_per_1000']:.3f}/1000 (rounds {freq['rounds']})")
    os.makedirs(OUT, exist_ok=True)
    json.dump(results, open(os.path.join(OUT, "sanity.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
