# v8-A2.1: tool re-validation (2026-11-24)

**Verdict: TOOL VALIDATED.** All three constructed controls gave their expected labels in 3/3 seeds.

No agent state has been analysed. Agents (confirmatory seeds 10–14) will be run only after the user replies "run confirmatory".

## 1. Lock

PROTOCOL_v8A21.md, SHA-256 `d519de709f7bb72fc2bd5d410a96b3fdd48ccabff5af92dcfc4eb170afb76ae2`, locked 2026-11-24T01:49:08Z.

## 2. Control results [constructed]

| control | seed | f_mid | ρ | H_B1 | median w [IQR], n | H_B2 | expected | matched |
|---|---|---|---|---|---|---|---|---|
| LATCH | 0 | 0.000 | 1.000 | SWITCH | 0.004 [0.004, 0.004], 101 | SWITCH | SWITCH / SWITCH | ✓ |
| LATCH | 1 | 0.000 | 1.000 | SWITCH | 0.004 [0.004, 0.004], 101 | SWITCH | SWITCH / SWITCH | ✓ |
| LATCH | 2 | 0.000 | 1.000 | SWITCH | 0.004 [0.004, 0.004], 101 | SWITCH | SWITCH / SWITCH | ✓ |
| COUNTER | 0 | 0.720 | 1.000 | GRADED | 0.004 [0.004, 0.004], 148 | SWITCH | GRADED / SWITCH | ✓ |
| COUNTER | 1 | 0.720 | 1.000 | GRADED | 0.004 [0.004, 0.004], 148 | SWITCH | GRADED / SWITCH | ✓ |
| COUNTER | 2 | 0.720 | 1.000 | GRADED | 0.004 [0.004, 0.004], 147 | SWITCH | GRADED / SWITCH | ✓ |
| COUNTER-SOFT | 0 | 0.720 | 1.000 | GRADED | ≥ 43.9 [43.9, 43.9], 215 | GRADED | GRADED / GRADED | ✓ |
| COUNTER-SOFT | 1 | 0.720 | 1.000 | GRADED | ≥ 43.9 [43.9, 43.9], 214 | GRADED | GRADED / GRADED | ✓ |
| COUNTER-SOFT | 2 | 0.720 | 1.000 | GRADED | ≥ 43.9 [43.9, 43.9], 215 | GRADED | GRADED / GRADED | ✓ |

## 3. Notes

1. **Fit boundary for COUNTER-SOFT.** A w of 43.9 is the logistic fit's grid boundary (|k| = 0.1). Each suffix's P(α) is linear in α, so the true width is "very wide". The GRADED label holds for any w ≥ 0.6.
2. **f_mid is identical across seeds** (0.000 or 0.720). This is expected: the opponent sequences are identical across seeds, and these controls' latents depend only on the opponent's sequence (and, for LATCH, on runs that the opponent's D sequence determines).
3. **Mean s by r (seed 0, r = 0 … 1):**
   - LATCH: 0, 0.02, 0.12, 0.16, 0.54, 0.79, 0.98, 1, … The mean is graded, but each individual s is 0 or 1, so f_mid = 0.
   - COUNTER: 0, 0.11, 0.23, 0.28, 0.38, 0.50, 0.61, 0.72, 0.77, 0.88, 1.00.
4. **B3 (s with recent history projected out) is degenerate for all controls.** In these low-dimensional models, the regression on rounds 17–18 picks out the latent itself, because the latent is correlated with recent opponent moves. Projecting it out removes d. This descriptive therefore cannot separate "latent" from "recent history" when the two are correlated. It will still be reported for agents, with this caveat.
5. **Closed-loop bimodality** (methods finding from v8-A2) is kept. It is the reason test 1 is now open-loop.

## 4. Next step

**Reply "run confirmatory"** to run tests 1 and 2 plus the descriptives on agent seeds 10–14. They will be written up in REPORT_v8A2.md before the exploratory seeds 0–9 are run.

## 5. Rerun

```bash
cd experiments/ipd-standing
for c in LATCH COUNTER COUNTERSOFT; do for s in 0 1 2; do .venv/bin/python -I -W ignore scripts/v8a21_run.py --control $c --seed $s; done; done
```
