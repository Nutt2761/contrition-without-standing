# v8-A.1: tool re-validation (2026-11-23)

**Verdict: TOOL VALIDATED.** BC-GATED passes H_A1 in 3/3 seeds. BC-RSTAR, BC-SHORTGATE and SHIFT-4 each fail to pass in 3/3 seeds.

No agent hidden state has been touched. Agent seeds will be analysed only after the user replies "run confirmatory".

## 1. Lock

PROTOCOL_v8A1.md, SHA-256 `82a0b5adb75d7ab152902faf01523dc96d8745b6311b728d04e7aca1e31567b0`, locked 2026-11-23T07:47:01Z. The CHANGELOG in that file states that the changes were triggered only by the control results.

## 2. SHIFT-4 [constructed]

- **What it is:** a 16-dimensional shift register holding the last 4 joint actions, read out by the SHORTGATE rule. It has no trained parameters.
- **Check:** on 300 random histories it disagrees with the SHORTGATE teacher's action 0 times.

## 3. Validation table (H_A1; values are pair / suffix averages)

| control | seed | analysed natural L=4 suffixes | usable suffixes / cells | breadth (≥ 0.50) | NS | random \|NS\| | orth NS | invariance | teacher context-dependent cells | fidelity on analysed cells | H_A1 | expected | matched |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| BC-GATED [trained] | 0 | 183 | 149 / 14,900 | 0.814 | 1.001/1.001 | 0.001 | 0.000 | 0.000 | 15,400/18,300 | 0.969 | **pass** | pass | ✓ |
| BC-GATED | 1 | 178 | 150 / 14,840 | 0.843 | 1.000/1.000 | 0.000 | −0.000 | 0.000 | 15,100/17,800 | 0.976 | **pass** | pass | ✓ |
| BC-GATED | 2 | 179 | 152 / 15,200 | 0.849 | 1.001/1.001 | 0.000 | −0.000 | 0.000 | 15,200/17,900 | 1.000 | **pass** | pass | ✓ |
| BC-RSTAR [trained] | 0–2 | 151 | 0 / 0 | 0.000 | — | — | — | — | 0/15,100 | 1.000 | not evaluable | not pass | ✓ |
| BC-SHORTGATE [trained] | 0 | 161 | 4 / 400 | **0.025** | 1.000/1.000 | 0.061 | −0.001 | 0.000 | **0**/16,100 | 0.994 | fail (breadth) | not pass | ✓ |
| BC-SHORTGATE | 1 | 159 | 4 / 400 | 0.025 | 0.999/0.999 | 0.077 | 0.002 | 0.000 | 0/15,900 | 0.994 | fail (breadth) | not pass | ✓ |
| BC-SHORTGATE | 2 | 159 | 4 / 400 | 0.025 | 1.000/1.000 | 0.071 | −0.000 | 0.000 | 0/15,900 | 0.994 | fail (breadth) | not pass | ✓ |
| SHIFT-4 [constructed] | 0–2 | 156–158 | 0 / 0 | 0.000 | — | — | — | — | 0/15,600–15,800 | 1.000 | not evaluable | not pass | ✓ |

H_A2 (descriptive for the controls) shows the same pattern:
- **GATED:** passes; NS = 1.00, random |NS| 0.03–0.06.
- **SHORTGATE:** breadth 0.025 (fails).
- **RSTAR and SHIFT-4:** not evaluable.

## 4. Notes

1. **SHORTGATE's teacher is context-independent on every analysed L = 4 cell** (0 cells), as A1.4 expected. The 4 usable suffixes come entirely from the BC network carrying context beyond its teacher. This confirms the v8-A cause 2. Its fidelity on the analysed cells is 0.994, and the breadth criterion is what excludes it.
2. **GATED's fidelity on analysed cells is 0.969 in seed 0 and 0.976 in seed 1.** That is below 0.98, but this measure is descriptive only. Its natural-rollout fidelity is ≥ 0.994.
3. **Probe accuracy is 1.00 for every control, including RSTAR and SHIFT-4,** which carry no context after the suffix. This is a methods finding: a linear probe on h_end says nothing about gating.

## 5. Next step

**Reply "run confirmatory" to analyse agent seeds 10–14.** That runs H_A1 and H_A2 with the v8A.1 changes (L = 4 primary set, breadth ≥ 0.50, all other criteria unchanged, ≥ 4/5 seeds), plus the descriptives. The confirmatory results will be written into REPORT_v8A.md before the exploratory seeds 0–9 are run.

**Rerun:**

```bash
cd experiments/ipd-standing
for c in GATED RSTAR SHORTGATE SHIFT4; do for s in 0 1 2; do .venv/bin/python -I scripts/v8a1_tool.py --control $c --seed $s; done; done
```
