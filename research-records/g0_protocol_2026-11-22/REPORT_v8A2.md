# v8-A2 (via PROTOCOL_v8A21): is the context gate a switch or graded? Results (2026-11-24)

- **Protocols:** PROTOCOL_v8A2 `d7c91e92…e3e7` + PROTOCOL_v8A21 `d519de70…6ae2`. The tool was validated in REPORT_v8A21_tool.md.
- **Trigger:** the run started after the user replied "run confirmatory".
- **Order:** the confirmatory section was written before the exploratory seeds were run.

## 1. CONFIRMATORY: seeds 10–14 [trained]

| seed | f_mid | ρ(r, mean s) | H_B1 | median w [IQR], n suffixes | H_B2 |
|---|---|---|---|---|---|
| 10 | 0.709 | 1.000 | GRADED | 0.119 [0.094, 0.159], 175 | SWITCH |
| 11 | 0.837 | 1.000 | GRADED | 0.101 [0.077, 0.140], 181 | SWITCH |
| 12 | 0.896 | 0.973 | GRADED | 0.114 [0.084, 0.147], 181 | SWITCH |
| 13 | 0.904 | 1.000 | GRADED | 0.081 [0.067, 0.106], 186 | SWITCH |
| 14 | 0.871 | 0.918 | GRADED | 0.128 [0.084, 0.194], 177 | SWITCH |

**Overall:** H_B1 = **GRADED** (5/5) and H_B2 = **SWITCH** (5/5).

**Claim (locked mapping):** "graded internal evidence with a thresholded readout".

### Descriptive results (seeds 10–14) [trained]

- **Mean s by r** (r = 0 → 1): rises smoothly, from 0.13–0.31 at r = 0 to 0.83–0.94 at r = 1.
  - At r = 0.5, the histograms are unimodal and sit in 0.25–0.5. Seed 10, bins of width 0.15 from −0.25: [0, 1, 6, 60, 33, 0, …].
- **Mean P(C) by r over the primary suffixes:** 0.00–0.14 at **every** r, including r = 0.
  - So P(C) never crosses 0.5, and r_cross is undefined in all 5 seeds.
- **Test 2, suffix-averaged P(C) vs α:** declines gradually (for example 0.85 → 0.05). Per suffix, though, the transitions are sharp (median w ≈ 0.1). The suffix-specific thresholds are spread across α, which is the v8-A2 averaging effect.
- **Relaxation** (30 steps of constant input, from h_α):
  - Constant CC drives every α toward the friendly end (final s −0.04 to 0.36).
  - Constant DD drives every α to the hostile end (final s 0.79–1.05).
  - States are therefore pulled toward an endpoint under sustained input, as attractor dynamics would predict. Over 30 steps they do not snap there immediately.
- **B3: s with the recent-history directions projected out** (rank of B: 12–13; not degenerate for agents):

  | seed | f_mid⊥ | label |
  |---|---|---|
  | 10 | 0.047 | SWITCH |
  | 11 | 0.287 | INTERMEDIATE |
  | 12 | 0.259 | INTERMEDIATE |
  | 13 | 0.041 | SWITCH |
  | 14 | 0.193 | INTERMEDIATE |

  ρ⊥ is 0.96–1.00 in every seed.

### Caveats on the claim [assumption; post-hoc, not part of the locked test]

1. **The open-loop contexts appear to put the agents in an "exploit" regime.**
   - An opponent that never reacts behaves like ALLC with scattered defections. The agents defect afterwards at every r (P(C) ≤ 0.14), even at r = 0, where s is 0.13–0.31 rather than 0.
   - So the graded s values are measured in a regime that is off the TFT ↔ ALLD behavioural axis. That they are graded shows the hidden state integrates the opponent's defection rate. It does not show that the reciprocal-context gate itself is graded.
2. **Part of the graded s is aligned with recent history.**
   - Once the subspace explained by rounds 17–18 is projected out, the intermediate fraction drops to 0.04–0.29.
   - The controls showed that this descriptive can also remove genuine latent variance when the latent correlates with recent moves, so it cannot settle the question.
3. **The per-suffix readout is sharp (w ≈ 0.1) and the relaxation is attractor-like.** Together this fits a picture of graded evidence accumulation feeding a thresholded, mode-like readout. But the "graded" half rests on a context family the agents may treat as a different opponent type (point 1).

## 2. EXPLORATORY: seeds 0–9 [exploratory][trained]

These were run after §1 was written, and nothing in §1 was changed.

| measure | seeds 0–9 |
|---|---|
| H_B1 | GRADED in **10/10** (f_mid 0.817–0.933; ρ 0.964–1.000) |
| H_B2 | SWITCH in **10/10** (median w 0.097–0.169; upper IQR quartile ≤ 0.232) |
| mean s at r = 0 / r = 1 | 0.11–0.34 / 0.78–0.93 |
| max mean P(C) over all r | 0.06–0.26 (never crosses 0.5) |
| f_mid⊥ (recent history projected out) | 0.021–0.307 (SWITCH in 3 seeds, INTERMEDIATE in 7) |

Exploratory claim: the same as the confirmatory one ("graded internal evidence with a thresholded readout"), with the same caveats.

## 3. Open issues

1. **The graded state was measured off the reciprocal manifold.** Open-loop opponents are non-reactive, so the agents treat them as exploitable (P(C) ≈ 0 at every r). A context family that is both open-loop **and** reciprocal-looking, such as teacher-forced TFT-like histories with injected defections, would be needed to show graded evidence on the TFT ↔ ALLD axis itself [assumption].
2. **Recent history vs latent is unresolved.** The B3 projection lowers f_mid substantially. The controls showed that B3 can also remove a genuine latent, so this remains open.
3. **This line of work is closed as planned.** v8-A2.1 was declared the last attempt on it. These results answer the locked question as posed; the caveats above are for the paper's discussion.

## 4. Rerun

```bash
cd experiments/ipd-standing
for s in $(seq 0 14); do .venv/bin/python -I -W ignore scripts/v8a21_run.py --agent --seed $s; done
```
