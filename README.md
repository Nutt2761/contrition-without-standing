# Contrition Without Standing: code, protocols and results

Anonymised research artefact for the manuscript *"Contrition Without Standing: A Three-Level Analysis of Error Repair in Learned Iterated Prisoner's Dilemma Agents"* (under double-blind review).

## Contents

| path | what it is |
|---|---|
| `research-records/g0_protocol_2026-11-22/` | every locked protocol file (`PROTOCOL*.md`, `GATE0_v8.md`), the lock record `LOCK.txt` (SHA-256 and UTC time per file) and the report written for each protocol |
| `experiments/ipd-standing/ipd_standing/` | environment, strategies, exact Markov-chain evaluation, PPO/A2C learners, interventions |
| `experiments/ipd-standing/scripts/` | one script per protocol step (training, battery, Gate 0, interventions, tool validation, post-hoc checks) |
| `experiments/ipd-standing/runs/` | final checkpoints for seeds 0–14, engineering/pilot runs, behaviour-cloned controls, logs |
| `experiments/ipd-standing/results/` | saved result files behind every table and figure |
| `paper/figures/` | `make_figures.py` and the generated figures |
| `paper/posthoc/` | post-hoc comparison scripts (Boerlijst et al. strategies, Axelrod-Python catalogue) |
| `paper/SUPPLEMENTARY.md`, `paper/NUMBERS.md` | supplementary material and the source of every number in the manuscript |

## Setup

Python 3.14, NumPy and PyTorch (versions in `experiments/ipd-standing/requirements.txt`).

```bash
cd experiments/ipd-standing
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Usage of each script is described in `experiments/ipd-standing/README.md`. Tables and figures regenerate from the saved results without retraining.

## Checking the locks

`research-records/g0_protocol_2026-11-22/LOCK.txt` lists the SHA-256 of each protocol file at lock time; `shasum -a 256 <file>` should reproduce it. The locks are self-timestamped, not registered with a third party.
