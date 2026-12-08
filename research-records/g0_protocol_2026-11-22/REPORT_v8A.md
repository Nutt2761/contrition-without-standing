# v8-A / v8-A.1: causal test of context gating — results (2026-11-23)

- **Protocols:** PROTOCOL_v8A `409b619c…ed9e` with PROTOCOL_v8A1 `82a0b5ad…67b0`.
- **Tool:** validated in REPORT_v8A1_tool.md.
- **Run:** after the user replied "run confirmatory".
- **Order:** this confirmatory section was written **before** the exploratory seeds 0–9 were run.

## 1. CONFIRMATORY: seeds 10–14 [trained]

- **Primary suffix set:** natural L = 4 suffixes (TFT-context natural filter from `runs/v6/battery_s*.json`).
- **TFT warm-up exclusions:** 0 in every seed.
- **Test split:** 50 states per context.

| seed | hyp. | analysed | usable suffixes / cells | breadth (≥ 0.50) | NS pair/suffix (≥ 0.7) | random \|NS\| (≤ 0.2) | orth NS (≤ 0.3) | invariance \|ΔP\| (≤ 0.1) | pass |
|---|---|---|---|---|---|---|---|---|---|
| 10 | A1 | 205 | 175 / 17,500 | 0.854 | 1.003 / 1.003 | 0.019 | −0.002 | 0.001 | ✓ |
| 10 | A2 | 205 | 175 / 17,500 | 0.854 | 1.002 / 1.002 | 0.015 | −0.003 | 0.001 | ✓ |
| 11 | A1 | 198 | 181 / 18,100 | 0.914 | 1.000 / 1.000 | 0.028 | 0.000 | 0.000 | ✓ |
| 11 | A2 | 198 | 181 / 18,100 | 0.914 | 1.000 / 1.000 | 0.000 | 0.000 | 0.000 | ✓ |
| 12 | A1 | 201 | 180 / 18,000 | 0.896 | 1.000 / 1.000 | 0.018 | −0.001 | 0.000 | ✓ |
| 12 | A2 | 201 | 180 / 18,000 | 0.896 | 1.001 / 1.001 | 0.005 | −0.000 | 0.000 | ✓ |
| 13 | A1 | 203 | 186 / 18,600 | 0.916 | 1.000 / 1.000 | 0.007 | 0.000 | 0.000 | ✓ |
| 13 | A2 | 203 | 186 / 18,600 | 0.916 | 1.000 / 1.000 | 0.004 | 0.000 | 0.000 | ✓ |
| 14 | A1 | 201 | 177 / 17,700 | 0.881 | 1.000 / 1.000 | 0.024 | −0.000 | 0.000 | ✓ |
| 14 | A2 | 201 | 177 / 17,700 | 0.881 | 1.000 / 1.000 | 0.016 | −0.000 | 0.000 | ✓ |

The random, orthogonal and invariance columns show the pair average. The suffix averages are identical to 3 decimals.

**H_A1: SUPPORTED (5/5). H_A2: SUPPORTED (5/5).**

**Claim (locked mapping):** "a low-dimensional context variable causally gates the repair policy (both directions)".

**Descriptive results (seeds 10–14)** [trained]:

| measure | values |
|---|---|
| k-subspace NS, k = 1 / 2 / 4 / 8 | 1.000–1.003 for every k (breadth 0.85–0.92) |
| NS by suffix length, L = 1 / 2 / 3 / 4 | 1.00 at every L (breadth 0.75 / 0.88 / 0.86–0.89 / 0.85–0.92) |
| NS when intervening at suffix step 1 / 2 | 0.937–1.014 / 0.960–1.019 |
| Linear-probe accuracy for context | 1.00 in every seed (**not evidence of mechanism**: it was also 1.00 for the context-free controls) |

The NS-by-L row describes persistence: the gating survives a 4-round identical suffix.

**Post-hoc geometry (descriptive, not locked; it does not change the verdict)** [trained]:

| seed | fraction of each donor–recipient difference along d (mean / min) | distance between context-end means | within-context spread (TFT / ALLD) |
|---|---|---|---|
| 10 | 0.998 / 0.986 | 5.64 | 0.13 / 0.07 |
| 11 | 1.000 / 1.000 | 6.09 | 0.00 / 0.00 |
| 12 | 1.000 / 0.997 | 6.21 | 0.05 / 0.01 |
| 13 | 0.999 / 0.997 | 6.74 | 0.23 / 0.01 |
| 14 | 1.000 / 0.996 | 6.56 | 0.03 / 0.02 |

**Interpretation caveat** [assumption]:
- At the end of each context, the agents' hidden states collapse onto two nearly fixed points, one per context. So the "low-dimensional context variable" is in practice the axis between two attractor-like end states.
- Because ≥ 98.6% of each pair difference lies along d, the projection swap is almost equal to a full-state swap. The near-zero random and orthogonal controls show this axis is specific, and the invariance test shows that moving within a context along d does not change behaviour.
- **What the test establishes:** the context's effect on the repair policy is carried by which end state the network is in, and that difference is one-dimensional. The effect persists through 4 identical suffix rounds.
- **What it does not establish:** a graded, continuously encoded "hostility" variable. The test was not designed to separate the two.

## 2. EXPLORATORY: seeds 0–9 [exploratory][trained]

These were run after §1 was written. Nothing above was changed because of them.

| measure | seeds 0–9: range |
|---|---|
| H_A1 pass | **10/10** |
| H_A2 pass | **10/10** |
| analysed / usable L = 4 suffixes | 201–205 / 166–187 |
| breadth | 0.818–0.925 |
| NS (pair = suffix) | 0.999–1.002 |
| random \|NS\| | 0.017–0.037 |
| orthogonal NS | −0.015 to 0.000 |
| invariance \|ΔP\| | 0.000–0.008 |
| k-curve (k = 1…8) | 0.999–1.004 |
| NS by L = 1…4 | 1.00 |
| NS when intervening at step 1 / 2 | 0.956–1.055 / 0.921–1.041 |
| probe accuracy | 1.00 |
| TFT warm-up exclusions | 0 |

**Exploratory claim:** the same as the confirmatory claim.

## 3. Open issues

1. **Two attractor-like end states.** The "low-dimensional variable" is, in practice, the axis between two attractor-like end states (§1, post-hoc geometry). A test of graded encoding, for example contexts with intermediate opponent cooperation rates, was not run [assumption].
2. **How the end states are reached is untested.** The test shows causal sufficiency at the context's end, not the dynamics by which the context drives the network into either state.
3. **Probe accuracy is uninformative.** It is 1.00 everywhere, including in the context-free controls, so it should not be cited as evidence.

## 4. Rerun

```bash
cd experiments/ipd-standing
for s in $(seq 0 14); do .venv/bin/python -I scripts/v8a1_agents.py --seed $s; done
.venv/bin/python -I scripts/v8a1_summary.py --group confirmatory
.venv/bin/python -I scripts/v8a1_summary.py --group exploratory
```
