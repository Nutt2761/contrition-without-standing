# PROTOCOL v3: diagnostics, tool re-validation, pilots (2026-11-22)

**Outcome: STOP at config selection.** None of C1–C3 met the health criterion on 2/2 pilot seeds. Main seeds 0–4 were not trained, and no G0/G1/G2 metric was computed on any A2C network.

## 1. Lock

- **File:** `PROTOCOL_v3.md`
- **SHA-256:** `5195fbfcfdb78ad8b8806be05cc8853ffbb9869b7c7f558ee80ed6192a46ec12`
- **Locked:** 2026-11-22T16:18:49Z, appended to `LOCK.txt`. Earlier files are untouched.

Details added before locking (all [added] in v3):
- **GAE:** TD error uses r/5. Truncation at 300 bootstraps from V. Value target = A + V.
- **Explained variance:** EV = 1 − Var(target − V) / Var(target).
- **Health measurement:** on the final checkpoint, 1,000 evaluation episodes each vs TFT and vs ALLD, ε = 0.05, stochastic policy.
- **D1:** exact product Markov chain on realized actions, truncated at t = 5,000.
- **G2 pair diversity:** checked after the 0.2 gap filter, so a test can no longer collapse onto a single history.
  - Distinctness key = the last-8 window.
  - Order: per-recipient cap 20 → total cap 2,000 → gap filter → diversity check.
  - (b) uses the same m and cap, has no gap filter, and needs ≥ 10/10 distinct histories. (b) pairs must have different last-8 windows.
- **Random control:** mean over 100 draws of |mean NS|.
- **BC-M3:** extracted from CTFT rollouts against the v2 pool (1,000 episodes); 1 BC seed.

## 2. D1, D2 and the hypotheses

D1: expected per-round reward, ε = 0.05, δ = 0.99 [analytic].

| pool | ALLD | TFT | CTFT | WSLS | GTFT | oracle | oracle − ALLD |
|---|---|---|---|---|---|---|---|
| v2 (uniform) | **2.831** | 2.235 | 2.246 | 2.528 | 2.129 | 3.042 | **0.210** |
| C2 | 2.221 | 2.357 | **2.447** | 2.441 | 2.421 | 2.828 | **0.606** |

- The oracle plays ALLD against 18 of the 26 v2 opponents.
- Cross-check against simulation: vs TFT, ALLC 2.812 and GTFT 2.702 match the earlier simulated B3 values.

D2: A2C vs TFT only, seed 96, lr 3e-4, GAE [trained].
- Final reward vs TFT = **2.800**, which is ≥ 2.5, so there is no implementation-bug stop.
- Critic EV stays ≈ 0 throughout (−0.07 → −0.015), yet the policy still learns.

**H1 is supported [analytic + trained].**
- In the v2 pool, ALLD is the best single fixed strategy, and the oracle's advantage over it is small (0.21).
- C1 converged exactly to ALLD's payoff profile: vs WSLS 2.93, vs TFT 1.37.
- C2 removed the ALLD attractor (vs ALLD 0.77) but still did not reach 2.5 vs TFT.

**H2 is partly supported [trained].**
- EV ≈ 0 in every run at lr 3e-4, including D2.
- At lr 1e-3 (C3), EV rises to 0.25–0.33, and reward vs TFT rises to 2.31–2.46.
- My working explanation [assumption]: value targets on a scale of about 50 (r/5, γ = 0.99) take too long for Adam's per-step movement to reach within about 1,560 updates. Not tested.

## 3. G2 tool re-validation (v3 rules; v2 BC nets reused) [trained]

Each cell shows pair-averaged / history-averaged values.

| net | G2-opp m; distinct r/d | NS | rand \|NS\| | orth NS | (b) ΔP | G2-own m; n; distinct r/d | NS | rand | orth | (b) | verdict | expected | matched |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| CTFT s0 | 2; 743/742 | 1.001/1.003 | 0.003/0.001 | −0.001/0.000 | 0.000/0.000 | 5; 44; 25/21 | 1.001/1.002 | 0.001/0.000 | −0.001 | 0.000 | pass both | pass both | Y |
| CTFT s1 | 2; 623/640 | 1.002/1.004 | 0.001 | −0.002 | 0.000 | 5; 41; 22/21 | 1.004/1.006 | 0.003 | −0.003 | 0.000 | pass both | pass both | Y |
| CTFT s2 | 2; 739/735 | 1.004/1.008 | 0.002 | −0.004 | 0.000 | 6; 42; 22/22 | 1.023/1.041 | 0.008 | −0.023 | 0.000 | pass both | pass both | Y |
| WSLS s0–2 | not evaluable (0 pairs with gap ≥ 0.2 at m = 2, 1) | — | — | — | — | not evaluable | — | — | — | — | no standing | no standing | Y |
| GTFT s0–2 | not evaluable | — | — | — | — | not evaluable | — | — | — | — | no standing | no standing | Y |
| **BC-M3 s0** (exploratory) | 2; 522/536 | 0.999/0.999 | 0.001 | 0.001 | −0.001 | 1; 1545; 966/957 | 1.008/1.009 | 0.003 | −0.006 | 0.014/0.016 | passes both | predicted to fail (b) | **N** |

- **Tool validation: PASS.**
- Secondary CTFT-target shift for BC-CTFT: 0.97–0.99 (G2-opp) and 0.97–1.00 (G2-own).
- **BC-M3:** G1 diff = 1.00. The memory-3 lookup agrees with CTFT on **99.93%** of training-distribution steps (83 contexts).
  - So on this distribution the tool **cannot distinguish** "standing" from a memory-3 lookup that reproduces it.
  - The planner's prediction (fails (b)) did not hold.

## 4. Pilots and selection [trained]

| config | seed | final reward vs TFT | vs ALLD | critic EV (last 1e6) | entropy end | pass |
|---|---|---|---|---|---|---|
| C1 | 90 | 1.372 | 1.147 | −0.015 | 0.03 | ✗ |
| C1 | 91 | 1.370 | 1.146 | −0.015 | 0.03 | ✗ |
| C2 | 92 | 2.126 | 0.769 | −0.016 | 0.65 | ✗ |
| C2 | 93 | 2.125 | 0.765 | −0.017 | 0.68 | ✗ |
| C3 | 94 | 2.313 | 0.519 | 0.249 | 0.69 | ✗ |
| C3 | 95 | 2.456 | 0.721 | 0.334 | 0.67 | ✗ |

**Selected config: none → STOP.**
- In C2 and C3, entropy stays near its maximum (0.693), and the agent cooperates too much against ALLD (0.5–0.8). The policy is not separating opponent types.
- Wall-clock: about 10.6 s per 1e6 steps (C1/C2) and 11.5 s (C3, running in parallel).

## 5. Full pipeline

**Not run.** Its precondition (a selected config) failed. No main seeds were trained, and no G0, G1 or G2 numbers exist for A2C.

## 6. Bugs fixed, open issues, rerun

**Bugs fixed after the lock: none.** The A2C code was checked against C8, V1 and V2, and no deviation was found. D2 confirms the training loop learns.

Maintenance edit: `scripts/a2c_pilot.py` was updated to the new `train()` return signature and pins `estimator="mc"`, so v2 stays reproducible. It does not affect any v3 result.

Open issues:
1. **A2C does not reach health under any pre-declared config.** A v4 is required, and that is your decision. The evidence points to critic learning (EV ≈ 0 at lr 3e-4) and to the agent failing to condition on opponent type in C2/C3 (high entropy). Value or reward scaling, budget, or the algorithm are candidates [assumption].
2. **Claim scope:** a future G2 pass would mean "standing or an equivalent finite-history lookup" (the BC-M3 result). Separating the two needs histories where the memory-3 lookup and standing disagree, and those almost never occur on this distribution.
3. **Thin G2-own samples:** BC-CTFT used only 41–44 pairs with about 22 distinct histories per side, just above the diversity floor of 10.
4. **Negative controls:** WSLS and GTFT are "no standing" because they are not evaluable (no pair reaches the 0.2 gap), not because NS < 0.3. That is the correct verdict under V5.

Rerun:

```bash
cd experiments/ipd-standing
.venv/bin/python -I scripts/d1_analytic.py
.venv/bin/python -I scripts/a2c_v3.py --config D2 --seed 96
for t in CTFT WSLS GTFT; do for s in 0 1 2; do .venv/bin/python -I scripts/tool_v3.py --net $t --seed $s; done; done
.venv/bin/python -I scripts/tool_v3.py --net M3
for c in "C1 90" "C1 91" "C2 92" "C2 93" "C3 94" "C3 95"; do set -- $c; .venv/bin/python -I scripts/a2c_v3.py --config $1 --seed $2; done
```
