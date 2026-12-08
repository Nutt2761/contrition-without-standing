"""POST-HOC (not pre-specified): how much of H*_main's evidence is specific to R*'s
DEFECT component?  On D* (R*/CTFT disagreement, 42 suffixes) R* cooperates on every
suffix, so a rule that always cooperates after the warm-up ties R* there.  This script
reports (i) all-C agreement on the natural set per seed, (ii) agent behaviour on the
natural suffixes where R* defects.  Reads experiments/ read-only.
Usage: experiments/ipd-standing/.venv/bin/python -I -B paper/posthoc/rstar_defect_check.py
"""
import json, os, sys
sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EXP = os.path.join(ROOT, "experiments", "ipd-standing")
sys.path.insert(0, EXP); sys.path.insert(0, os.path.join(EXP, "scripts"))
from analyze_v6 import NAT, SUFFIXES, key  # noqa: E402
from analyze_v7 import D_STAR, RSTAR  # noqa: E402

keys = [key(s) for s in SUFFIXES]
rdef = [k for k in keys if RSTAR[k] < 0.5]
out = dict(label="POST-HOC", n_Dstar=len(D_STAR), Dstar_where_Rstar_cooperates=sum(RSTAR[k] >= 0.5 for k in D_STAR),
           n_Rstar_defect_suffixes=len(rdef), per_seed={})
for sd in (10, 11, 12, 13, 14):
    S = json.load(open(os.path.join(EXP, "runs", "v6", f"battery_s{sd}.json")))["suffixes"]
    nat = [k for k in keys if S[k]["freq_per_1e5"] >= NAT]
    rn = [k for k in rdef if k in nat]
    a = {k: S[k]["mean"] >= 0.5 for k in keys}
    out["per_seed"][sd] = dict(allC_agree_nat=sum(a[k] for k in nat) / len(nat), n_Rstar_defect_nat=len(rn),
                               agent_defects_on_Rstar_defect_nat=sum(not a[k] for k in rn) / len(rn),
                               mean_PC_on_Rstar_defect_nat=sum(S[k]["mean"] for k in rn) / len(rn))
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "rstar_defect_check.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
