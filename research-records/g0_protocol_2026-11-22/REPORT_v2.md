# PROTOCOL v2: harness re-validation, BC tool validation, A2C pilot (2026-11-22)

No G0/G1/G2 metric was computed on any A2C network, no hidden state of an A2C network was probed, and main seeds 0–4 were not trained.

## 1. Protocol versions

| file | SHA-256 | locked (UTC) |
|---|---|---|
| PROTOCOL.md (v1, unchanged) | `943ee193…bdb5` | 15:50:49Z |
| PROTOCOL_v2.md | `3e653508bdbe1d607713f6d5471b91715c61f73c93813e4a9ebd866498bec757` | 16:02:27Z |
| PROTOCOL_v2.1.md (pre-declared lr change) | `947955bfed96e8486d4bcc7ed4ab1c6551a2180aefdd5291fd1f2e8b74eed040` | 16:07:52Z |

All entries are in `LOCK.txt`, and the v1 lines were left untouched. Details I added before locking are tagged [added] in v2:
- **C6, CTFT rule correction.** v1 omitted "it was good". The requester's rule (Boyd 1989) is now used everywhere. The old rule survives only as `CTFT_v1`, for regression against the earlier REPORT.
- **Exact G2 definitions:** swaps, signed shift, random-control statistic, rollout sizes, the rule for falling back to a smaller m, and the gap-exclusion fallback when fewer than 20 pairs survive.
- **BC settings:** 3,000 episodes, 30 epochs, Adam 1e-3.
- **A2C settings:** reward/5, Monte Carlo returns with a bootstrap at truncation, normalized advantages, log-probability on the intended action.
- **"End of training"** means the last 1e6 steps.

## 2. Regression and v2 sanity [simulated]

Regression:
- `--rule v1`: **192/192** cells match REPORT.md.
- `--rule v2`: 185/192. The 7 cells that differ are CTFT–TFT, TFT–CTFT and GTFT–CTFT in B3. This is expected from C6.

| policy | G0.1 vs CTFT (2-sided) | vs TF2T (2-sided) | vs TFT (agent-only) | G0.2 TFT/TF2T | G0.3 | G0.4 P(D) / ALLD | G1 diff | partner-repair (exploratory) | expected | matched |
|---|---|---|---|---|---|---|---|---|---|---|
| CTFT | 0.961–0.962 | 0.969–0.971 | 0.979–0.981 | 1 / 1 | 1.00 | 1.00 / 0.02 | 1.00 | 0.615–0.663 | passes G0 and G1 | **Y** |
| WSLS | 0.47–0.51 | 0.47–0.51 | 0.54–0.58 | 0 / 0 | 1.00 | 1.00 / 0.49 | 0 | 0.42–0.47 | fails G1 | Y |
| TFT | 0.64–0.66 | 0.97 | **0.54–0.60** | 0 / 1 | 0.00 | 1.00 / 0.02 | 0 | 0.44–0.48 | fails G0.1, G0.2, G0.3 | Y |
| GTFT | 0.93 | 0.97 | 0.94–0.95 | 0.53–0.60 / 1 | 0.33 | 0.67 / 0.34 | 0 | 0.90–0.91 | report only | — |
| ALLC | 0.97 | 0.98 | 0.98 | 1 / 1 | 1.00 | 0.00 / 0.99 | 0 | 0.97 | fails G0.4 | Y |

Memory-k LL gap for CTFT (nats/decision, k=1 / k=2), split by held-out subset:

| subset | k=1 | k=2 |
|---|---|---|
| named | 0.045 | 0.019 |
| m1 | 0.039 | 0.013 |

The other policies are all ≈ 0.

## 3. G2-own: suffix [simulated]

Exhaustive enumeration over histories of length ≤ 9 gives **m\* = 8**, which equals the enumeration bound. So the suffix is unbounded in principle, because the CD/DC echo keeps own standing different indefinitely.
- Own bad: `DC CD DC CD DC CD DC CD DC`
- Own good: `CC CD DC CD DC CD DC CD DC`

Opponent standing is good in both.

In the rollouts, the m actually used (the largest m with ≥ 20 pairs, pooled held-out) was **6 / 5 / 8** for BC-CTFT seeds 0 / 1 / 2.

## 4. BC fidelity and tool validation [trained]

| teacher | agreement (pooled; named; m1) | GTFT KL | requirement |
|---|---|---|---|
| CTFT s0–2 | 1.0000 / 0.99999 / 0.99996; same in both subsets | — | met |
| WSLS s0–2 | 1.0000 | — | met |
| GTFT s0–2 | 1.0000 | 0.00013 | met |

Tool validation, pooled held-out set:

| net | opp (a) | opp (b) | opp rand | opp orth | opp full | own (a) | own (b) | own rand / orth | own full | expected | result |
|---|---|---|---|---|---|---|---|---|---|---|---|
| CTFT s0 | 0.981 | −0.000 | 0.002 | −0.001 | 0.980 | **0.129** | −0.000 | 0.004 / −0.059 | 0.070 | pass both | **FAIL (own)** |
| CTFT s1 | 0.987 | −0.000 | 0.002 | −0.004 | 0.984 | 0.996 | −0.000 | 0.001 / −0.003 | 0.993 | pass both | pass |
| CTFT s2 | 0.979 | −0.000 | 0.002 | −0.003 | 0.976 | 0.970 | −0.000 | 0.009 / −0.020 | 0.950 | pass both | pass |
| WSLS s0–2 | −0.000 | 0.000 | 0.000 | 0.000 | 0.000 | −0.000 | 0.000 | 0 / 0 | 0.000 | fail both | fail ✓ (gap fallback) |
| GTFT s0–2 | ≤ 0.003 | −0.000 | ≤ 0.001 | ≤ 0.002 | ≤ 0.001 | 0.000 | 0.000 | 0 / 0 | ≤ 0.001 | fail both | fail ✓ (gap fallback) |

- **G2-opp:** BC-CTFT passes in 3/3 seeds, and also in each held-out subset separately. Controls are about 0.
- **G2-own:** passes in 2/3 seeds. Under the locked rule, **tool validation FAILS**.

Diagnosis. In every seed, the G2-own pairs come from **one bucket containing only 1 distinct own-bad history**. The own-good side has 229 / 2,892 / 32 distinct histories in seeds 0 / 1 / 2.
- **Seed 0:** that single history is `…DD DD DC`. On it, BC-CTFT gives P(C) = 0.072 at t+2 while the teacher gives 1.0. This is the 0.4% infidelity, and it falls exactly on the one state shared by every pair. That explains why even the full swap gives only 0.070.
- **Seeds 1 and 2:** they pass, but on a sample of a single own-bad state, so the pass is not evidence either.
- **Conclusion:** the tool, as specified, cannot validate G2-own. The cause is pair selection (longest suffix, ≥ 20 pairs counted, not distinct states). The BC model is adequate apart from that one state.

Descriptive probes (held-out accuracy, majority base rate in parentheses):

| net | own standing | opp standing |
|---|---|---|
| CTFT | 1.00 (0.97) | 1.00 (0.54) |
| WSLS | 0.96 (0.67) | 0.93–0.94 (0.65) |
| GTFT | 0.98 (0.95) | 0.986 (0.55) |

GTFT and WSLS decode standing linearly well, yet behave without it. This shows why correlational probes are not enough.

## 5. Pilot health [trained]

Reward is the mean raw per-round payoff over the last 1e6 steps.

| pilot | vs TFT | vs ALLD | vs CTFT | GTFT | WSLS | ALLC | M1 mean (range) | entropy start → end | health |
|---|---|---|---|---|---|---|---|---|---|
| seed 99, lr 3e-4 | **1.486** | 1.083 | 1.501 | 2.521 | 2.855 | 4.605 | — | 0.64 → 0.25 | **fail** |
| seed 98, lr 1e-3 (v2.1) | **1.525** | 1.077 | 1.564 | 2.513 | 2.858 | 4.632 | 2.92 (1.25–4.24) | 0.62 → 0.22 | **fail** |

- **Both pilots converged to near-ALLD play.** Payoffs match ALLD's against each opponent: vs GTFT 2.46, WSLS 2.93, TFT ≈ 1.1–1.3.
- **The critic never fit:** value loss stays at 300–360.
- **Gradient norms** run 17–175, above the 0.5 clip.
- **Wall-clock:** about **10.4 s per 1e6 steps** (1 thread). The first interval of seed 98 took 29.7 s because the BC jobs were running alongside. A main seed takes about 105 s, so 5 seeds take about 9 min sequentially.

The pre-declared change is used up. **Under v2.1 no further change is permitted.**

## 6. Discrepancies, open issues, rerun

1. **G2-own tool validation fails.** The pair-selection rule is degenerate: 1 distinct own-bad history per seed. A fix needs v3, for example a minimum number of distinct histories per class, or a cap on pairs per state. Because of C5, A2C analysis is blocked until then.
2. **A2C health fails twice.** This is your decision, and it needs v3. My candidate diagnosis is critic learning (large return scale with MC returns), but I have not tested it [assumption]. Possible directions: GAE or n-step returns, value normalisation, a different γ or budget.
3. **The C6 rule correction changes some v1-rule numbers** in the earlier REPORT.md (7 B3 cells). The G1 pair is unchanged.
4. **Negative-control fallback:** WSLS and GTFT used the gap-exclusion fallback in every test (all pairs had gap < 0.05). The fail verdicts are therefore computed on all pairs.

Rerun:

```bash
cd experiments/ipd-standing
.venv/bin/python -I scripts/regression.py --rule v1
.venv/bin/python -I scripts/sanity_v2.py
for t in CTFT WSLS GTFT; do for s in 0 1 2; do .venv/bin/python -I scripts/bc_g2.py --teacher $t --seed $s; done; done
.venv/bin/python -I scripts/a2c_pilot.py --seed 99 --lr 3e-4
.venv/bin/python -I scripts/a2c_pilot.py --seed 98 --lr 1e-3
```
