# v8 Gate 0: does standing pay beyond memory-2? (analytic only)

**Verdict: GATE 0 FAILS.**

"Standing does not pay beyond memory-2 against this opponent space."

No neural network was trained, and no PROTOCOL_v8 draft was written (the locked rule requires a pass first). Every value in this report is [analytic].

## 1. Lock

- **File:** GATE0_v8.md
- **SHA-256:** `fb3fead61ca249ef85ad6adace56a905a4c04f11875978781a5842985c5238ff`
- **Locked:** 2026-11-23T04:48:54Z, before any computation.

Clarifications fixed in the file before locking:
- **The 8 Boerlijst states** are (own, opponent) move tags in the order (C,C), (C,Dg), (C,Db), (Dg,C), (Dg,Db), (Db,C), (Db,Dg), (Db,Db).
  - C = cooperated; Dg = defected and still in good standing (a justified defection); Db = defected and now in bad standing.
  - This order reproduces the paper/posthoc vectors for cTFT, Remorse and Pavlov.
- **Value** is computed by an exact linear solve over the reachable product chain, starting after 10 rounds of CC have been fed to both players.
  - Under this convention, Prober defects forever.
- **best_M2 is exhaustive** over all 65,536 memory-2 policies, so the hill-climb cross-check was not needed.

## 2. Regression and encoding checks

| check | target | obtained | pass |
|---|---|---|---|
| CTFT on C2 (pool-weighted) | 2.4469 | 2.44688 | ✓ |
| R\* on C2 | 2.4428 | 2.44277 | ✓ |
| q-encoding of cTFT / Remorse / WSLS = named rule (vs TFT, ALLD, GTFT) | equal | identical to 5 decimals | ✓ |
| R\* as an M2 policy = R\* FSM (vs TFT) | equal | 2.7832 = 2.7832 | ✓ |

## 3. Top-15 opponents by Δ_o = best_S − best_M2

The opponent space has 283 strategies:

| family | count |
|---|---|
| deterministic memory-one | 16 |
| q-strategies | 256 |
| named | 11 |

The top-15 table:

| # | opponent | Δ_o | best_S | best_M2 (16 bits; bit = 1 means C) | V(CTFT\|o) | V(R\*\|o) | o's coop vs CTFT | standing-favouring? |
|---|---|---|---|---|---|---|---|---|
| 1 | q00000001 | **+0.147** | q00000110 | 0010000000110000 | 1.094 | 0.514 | 0.053 | no (V, coop) |
| 2 | q10110000 | +0.132 | q00101010 | 0100010100010001 | 1.541 | 1.665 | 0.264 | no (V, coop) |
| 3 | q10000001 | +0.121 | q10000111 | 1011100010111000 | 1.383 | 1.290 | 0.193 | no (V, coop) |
| 4 | q00110000 | +0.108 | q00000010 | 0000000000000000 | 1.089 | 0.507 | 0.050 | no (V, coop) |
| 5 | q00010001 | +0.098 | q00000110 | 0110011000110011 | 1.094 | 0.515 | 0.053 | no |
| 6 | q10100000 | +0.096 | q00101000 | 0100010000000000 | 1.526 | 1.636 | 0.257 | no |
| 7 | q00010000 | +0.094 | q00000110 | 0010001000100000 | 1.089 | 0.507 | 0.050 | no |
| 8 | q00110010 | +0.066 | q00000010 | 0000000100010000 | 1.924 | 1.306 | 0.332 | no |
| 9 | q01100100 | +0.061 | q11001011 | 1001100111011101 | 2.394 | 2.468 | 0.562 | no (Δ) |
| 10 | q10110100 | +0.060 | q00111011 | 0101010100010101 | 2.606 | 2.896 | 0.694 | no (Δ) |
| 11 | q10110110 | +0.060 | q00111011 | 0101010100010101 | 2.755 | 2.902 | 0.755 | no (Δ) |
| 12 | q00110100 | +0.059 | q00001010 | 0000000100010000 | 2.143 | 1.941 | 0.406 | no |
| 13 | q00100001 | +0.058 | q00000010 | 0000000000010000 | 1.095 | 0.515 | 0.053 | no |
| 14 | q01100010 | +0.058 | q11000011 | 1001100011011101 | 2.189 | 1.385 | 0.483 | no |
| 15 | q11000001 | +0.058 | q10010111 | 1011101010111010 | 2.057 | 1.468 | 0.403 | no |

By family:
- **Deterministic memory-one:** max Δ = 0.000 (memory-2 always matches standing).
- **q-strategies:** max Δ = 0.147, mean Δ = 0.013.
- **Named strategies:** max Δ = 0.0036 (vs CTFT). Two are negative: GRIM −0.107 and Prudent Pavlov −0.236, where memory-2 beats every standing rule.
- **Cooperative opponents** (V(CTFT) ≥ 2.0 and coop ≥ 0.5): 156 of them, with max Δ = **0.061** (q01100100).

**Top-3 trajectories** (noise-free; own error injected at t = 0, then 8 rounds; pairs are own/opponent):

| opponent | CTFT vs o | best_S vs o | best_M2 vs o | intuition |
|---|---|---|---|---|
| q00000001 (cooperates only in (Db,Db)) | DD CC CD DD DD DD DD DD DD | DD DC CD DD DC CD DD DC CD | DD DC DD CD DD DC DD CD DD | Standing lets the agent time a re-entry into the one "both bad" state where this opponent cooperates, then exploit it in a cycle. The advantage comes from **exploitation**, not cooperation. |
| q10110000 | DC CC CC CC … | DC DC DC DC … | DC DC DC DC … | The opponent keeps cooperating with a partner in bad standing. Standing (and memory-2) let the agent stay "bad" and keep exploiting it. The gain over M2 comes from handling noise better. |
| q10000001 (cooperates only in (C,C) and (Db,Db)) | DC CD CD DD DD … (stuck) | DC CD DD CC CC … | DC CD DD DC DD CD … | The opponent resumes cooperation only after a mutual unjustified defection, a "handshake". Standing identifies when that handshake has happened, but CTFT itself cannot cooperate with this opponent (V = 1.38). |

## 4. P8, A(P8), verdict, sensitivity

- **Standing-favouring opponents:** 0. Four have Δ ≥ 0.10, but all fail V(CTFT) ≥ 2.0 and coop ≥ 0.5, because they are defection-heavy.
- **P8:** cannot be built (K = 0), so A(P8) = 0. For reference, A on C2 itself is 0.0006.
- **Verdict:** GATE 0 FAILS.
- **Sensitivity (descriptive):** A = 0 for every K ∈ {1, 2, 3, 4} and every added weight ∈ {20%, 40%, 60%}.

## 5. G1-pattern frequencies under P8

**Not applicable.** P8 is undefined because there are no standing-favouring opponents. The v5 natural frequencies (training pool C2) are in REPORT_v5 §3.

## 6. PROTOCOL_v8_DRAFT

**Not written.** The gate failed.

**Interpretation:**
- Across the 16 memory-one, 256 standing-based and 11 named opponents, standing beats the best memory-2 policy by ≥ 0.10 only against defection-heavy opponents. Against those, the gain is exploitation, and CTFT itself does not achieve cooperation.
- Against every opponent that supports cooperation, memory-2 is within 0.061 of the best standing rule.
- Under ε = 0.05 and δ = 0.99, this ecology therefore gives standing no pressure to emerge over memory-2 rules such as R\*. That is consistent with the v5–v7 findings, and it argues against expecting standing from a P8-type pool change.

## 7. Wall-clock and open issues

**Wall-clock:** the full evaluation (309 opponents × 65,536 M2 policies + 257 S agents) took about 14 s on 9 processes. The analysis took about 1 s.

**Open issues** (each [assumption]; none tested):
1. **The opponent space is finite and deterministic, apart from GTFT and C2.** Stochastic standing-based or longer-memory opponents could behave differently.
2. **Δ depends on ε and δ.** Lower noise or a longer horizon might change the gap, but neither was examined, as locked.
3. **The comparison is asymmetric.** It compares the best fixed standing rule with the best fixed memory-2 rule. An agent that infers opponent type in context (as the trained agents do) is bounded by these per-opponent optima, which is exactly how A was defined.

**Rerun:**

```bash
cd experiments/ipd-standing
OMP_NUM_THREADS=1 NPROC=9 .venv/bin/python -I scripts/gate0_v8.py
.venv/bin/python -I scripts/gate0_v8_analyze.py
```
