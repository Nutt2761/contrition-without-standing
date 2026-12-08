# ipd-standing

Evaluation harness for the locked protocol in `research-records/g0_protocol_2026-11-22/PROTOCOL.md` (see `LOCK.txt` for its SHA-256). No networks yet: G0 and G1 evaluators are implemented, G2 is an interface stub (standing labels and pair selection work; interventions raise NotImplementedError).

## Setup (own venv; Python 3.14, numpy pinned)

```bash
cd experiments/ipd-standing
/opt/homebrew/bin/python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Rerun

```bash
cd experiments/ipd-standing
.venv/bin/python -I scripts/regression.py
.venv/bin/python -I scripts/sanity.py
```

`regression.py` reproduces REPORT.md B2/B3 and writes `results/regression.json` (~17 s). `sanity.py` runs G0 (seeds 0–4), the G1 probe, the memory-1/2 fits and the probe-history frequency for CTFT, WSLS, TFT, GTFT and ALLC, and writes `results/sanity.json` (~11 s).

## PROTOCOL v2 / v2.1 runs

```bash
.venv/bin/python -I scripts/regression.py --rule v1     # 192/192 vs REPORT.md (v1 CTFT rule)
.venv/bin/python -I scripts/regression.py --rule v2     # differences due to C6 rule correction
.venv/bin/python -I scripts/sanity_v2.py
.venv/bin/python -I scripts/bc_g2.py --teacher CTFT --seed 0   # CTFT|WSLS|GTFT x 0|1|2, ~70 s each
.venv/bin/python -I scripts/a2c_pilot.py --seed 99 --lr 3e-4   # pilot only (seeds 98/99), ~105 s
```

Outputs: `results/sanity_v2.json`, `results/regression_rule*.json`, `runs/bc/*.json|.pt`, `runs/pilot_seed*/`. The A2C pilot logs health quantities only (PROTOCOL_v2 C9).

## Layout

- `ipd_standing/policies.py`: `act(history) -> P(C)` interface plus the scripted strategies
- `ipd_standing/env.py`: noisy game, observation encoder, recovery metric
- `ipd_standing/pools.py`: train and held-out pools
- `ipd_standing/g0.py`, `g1.py`: evaluators, with thresholds locked from PROTOCOL.md
- `ipd_standing/g2.py`: G2 stub
- `scripts/`: regression and sanity runners
