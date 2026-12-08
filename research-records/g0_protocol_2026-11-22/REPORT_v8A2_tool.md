# v8-A2: tool validation on constructed controls (2026-11-23)

**Verdict: TOOL NOT VALIDATED → STOP.** Neither control produced its expected labels in 3/3 seeds.

No agent seed has been analysed under v8-A2, and "run confirmatory" cannot be acted on under this protocol.

## 1. Lock

PROTOCOL_v8A2.md, SHA-256 `d7c91e9241c6f32729f6924897d6ba1dee926f4359a7725b3c3f430da8b7e3e7`, locked 2026-11-23T08:04:27Z.

## 2. Control results [constructed]

| control | seed | f_mid | ρ (mean s vs q) | H_B1 | w | P(α) range | H_B2 | expected | matched |
|---|---|---|---|---|---|---|---|---|---|
| LATCH | 0 | 0.113 | 1.000 | INTERMEDIATE | 0.004 | 0.734 | SWITCH | SWITCH / SWITCH | ✗ |
| LATCH | 1 | 0.081 | 1.000 | SWITCH | 0.004 | 0.742 | SWITCH | SWITCH / SWITCH | ✓ |
| LATCH | 2 | 0.116 | 1.000 | INTERMEDIATE | 0.004 | 0.742 | SWITCH | SWITCH / SWITCH | ✗ |
| COUNTER | 0 | 0.231 | 1.000 | INTERMEDIATE | 0.829 | 0.817 | GRADED | GRADED / SWITCH | ✗ |
| COUNTER | 1 | 0.200 | 1.000 | INTERMEDIATE | 0.810 | 0.817 | GRADED | GRADED / SWITCH | ✗ |
| COUNTER | 2 | 0.209 | 1.000 | INTERMEDIATE | 0.848 | 0.816 | GRADED | GRADED / SWITCH | ✗ |

Descriptive details:
- **q at which P(C) crosses 0.5:** LATCH 0.15–0.18; COUNTER 0.28–0.29.
- **Mean s by q (seed 0), q = 0 … 1:**
  - LATCH: 0.00, 0.27, 0.53, 0.75, 0.92, 0.97, 0.99, …
  - COUNTER: 0.00, 0.16, 0.33, 0.55, 0.78, 0.93, 0.99, …
- **P(α), seed 0:**
  - LATCH: a single step at α = 0.5 (0.77 → 0.03).
  - COUNTER: a gradual decline (0.88 → 0.07).

## 3. Diagnosis

1. **COUNTER test 2 is GRADED, not SWITCH.** This is the anticipated risk 2. The mean P(C) at each α averages over suffixes that move the latent r by different amounts, so the gate threshold falls at a different α for each suffix. The averaged curve is therefore gradual even though every individual readout is a hard threshold. As specified, test 2 measures the **suffix-averaged** behaviour, which cannot reveal a thresholded readout of a graded latent.
2. **COUNTER test 1 is not GRADED** (f_mid 0.20–0.23 < 0.40). This was **not anticipated**.
   - Closed-loop feedback is the cause. Once the gate opens, the control defects, and TFT-q copies that D, so the opponent's realised defection rate rises and the latent saturates.
   - For q ≥ 0.4, most warm-ups end near s ≈ 1. At q = 0.5, 83/100 fall in the top bin.
   - So a graded integrator, playing in closed loop, produces a **bimodal** distribution of end states. Test 1 confounds the representation (graded vs binary latent) with the closed-loop dynamics (self-reinforcing gating).
3. **LATCH test 1 sits just above the SWITCH threshold** (f_mid 0.081–0.116). This is the anticipated risk 1. s also reflects the recent-rounds one-hot through d, so warm-ups that end with mixed recent rounds give intermediate s even though m is binary.

**Implication:** as specified, the two tests do not separate a switch from a graded representation. The graded ground truth looks switch-like in its states and graded in its behaviour, which is the opposite of what the protocol assumed. A result on the agents would therefore not be interpretable.

## 4. Status

STOPPED.

Candidate fixes, for your decision only [assumption; none tested]:
- **Test 1:** use open-loop contexts (teacher-forced opponent and agent histories with controlled defection rates) instead of closed-loop play. Measure s on the latent-aligned component only, for example by projecting out the directions explained by the recent-rounds one-hot.
- **Test 2:** measure the transition width per suffix (the median w over suffixes) rather than on the suffix-averaged P(C).

## 5. Rerun

```bash
cd experiments/ipd-standing
for c in LATCH COUNTER; do for s in 0 1 2; do .venv/bin/python -I -W ignore scripts/v8a2_run.py --control $c --seed $s; done; done
```
