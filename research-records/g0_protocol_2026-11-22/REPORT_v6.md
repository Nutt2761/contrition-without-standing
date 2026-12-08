# PROTOCOL v6: repair-rule characterisation (2026-11-23)

No training was run. The v5 conclusions are unchanged. Seeds 5–9 are primary; seeds 0–4 are [exploratory].

## 1. Lock and setup

- **Lock:** PROTOCOL_v6.md, SHA-256 `e29d5c6e73fa58607f84ab0aaf934b8cbab3064b009d149249aeecfe2512f276`, locked 2026-11-23T01:34:24Z, before any battery output existed.
- **Clarifications added before the lock:**
  - Rules are evaluated on the canonical history (CC)×10 + S. Real warm-ups always end in ≥ 10 CC rounds, so the result is identical.
  - R_IS's own(n−2) falls inside the warm-up when L = 1. It is set to C only before round 0 in rollouts.
  - Agreement is the unweighted fraction of suffixes.
  - Smoothed log-likelihood: q = (1−ε)r + ε(1−r), with ε = 0.01.
  - Window counting follows §A of the protocol.
  - The top-10 disagreements are pooled over the primary seeds.
- **Battery:** 100/100 warm-ups completed in every seed. Each seed had about 2.0M rollout rounds (20,000 episodes).
- **D_IS/CTFT:** 53 of the 340 suffixes. D_IS/CTFT ∩ natural filter contains 46–49 suffixes per seed, so every seed is evaluable. The natural set itself holds 284–289 of the 340 suffixes.

## 2. H_IS verdict [trained]

| seed | \|D ∩ nat\| | agreement with IS (≥ 0.80) | agreement with CTFT (≤ 0.20) | supports H_IS |
|---|---|---|---|---|
| 5 | 48 | 0.479 | 0.521 | ✗ |
| 6 | 47 | 0.468 | 0.532 | ✗ |
| 7 | 49 | 0.408 | 0.592 | ✗ |
| 8 | 48 | 0.479 | 0.521 | ✗ |
| 9 | 49 | 0.367 | 0.633 | ✗ |
| 0–4 [exploratory] | 46–49 | 0.375–0.469 | 0.531–0.625 | ✗ (0/5) |

**H_IS: NOT SUPPORTED** (0/5 primary seeds; 0/5 exploratory seeds).

## 3. Candidate table: seeds 5–9, mean [min, max] [trained]

| rule | (i) natural set | (ii) all 340 | (iii) D_IS/CTFT (all / natural) | log-lik (all) |
|---|---|---|---|---|
| **CTFT** | **0.858 [0.843, 0.875]** | 0.857 | 0.581 / 0.560 | −0.718 |
| IS | 0.837 [0.801, 0.868] | 0.832 | 0.419 / 0.440 | −0.856 |
| TFT | 0.603 | 0.622 | 0.072 / 0.074 | −1.789 |
| WSLS | 0.587 | 0.622 | 0.675 / 0.643 | −1.785 |
| GTFT | 0.603 | 0.622 | 0.072 / 0.074 | **−0.588** |
| ALLD | 0.123 | 0.168 | 0.072 / 0.074 | −3.816 |

- **Best by (i): R_CTFT (0.858 ≥ 0.80)**, which counts as "identified" under the locked rule.
- **Caveat:** on the 53 suffixes where CTFT and IS disagree, the agent follows CTFT only 56–58% of the time. So CTFT is the best candidate, but not a precise description.
- GTFT has the best log-likelihood only because its probabilistic predictions are less heavily penalised. Its action agreement is low.
- Exploratory seeds 0–4: same ranking, with CTFT 0.860 and IS 0.832.

## 4. Ten most frequent natural suffixes where the agent disagrees with CTFT (seeds 5–9) [trained]

| suffix | agent P(C) | CTFT | IS | TFT | WSLS | GTFT | frequency per 10^5 |
|---|---|---|---|---|---|---|---|
| CD DC CD | 0.991 | D | C | D | D | 0.33 | 2672 |
| DD CD | 0.927 | D | C | D | D | 0.33 | 2079 |
| CD DD | 1.000 | D | D | D | C | 0.33 | 1402 |
| DC CC DC CD | 0.462 | C | C | D | D | 0.33 | 859 |
| DD DD CD | 0.946 | D | C | D | D | 0.33 | 687 |
| DD CD DD | 1.000 | D | D | D | C | 0.33 | 672 |
| CD DD DD | 1.000 | D | C | D | C | 0.33 | 553 |
| DD DD DD CD | 0.945 | D | C | D | D | 0.33 | 471 |
| DD CD DD DD | 1.000 | D | C | D | C | 0.33 | 456 |
| DD DD CD DD | 1.000 | D | D | D | C | 0.33 | 441 |

The disagreements fall into two groups:
- **After `…CD` where the agent defected two rounds earlier:** the agent cooperates, as IS predicts.
- **After mutual `DD`:** the agent cooperates, as WSLS predicts.

Neither single candidate covers both.

**[post-hoc, not locked; hypothesis only]** A rule R\*: "D only if the last round is CD and own(n−2) = C; otherwise C". It agrees 0.923–0.986 with the agent on the natural set in seeds 5–9.

Mean P(C) by the last two rounds:
- CC CD: 0.06
- CD CD: 0.12
- DD CD: 0.79
- DC CD: 0.87
- every window ending in DD: ≥ 0.998

**The post-warm-up regime does not transfer to play from the start.** R\* predicts cooperation after DD, yet the agents cooperate only about 0.01 against ALLD (v5). The rule found here therefore describes the regime after a cooperative warm-up. The opening context (more than 4 rounds back) changes behaviour, consistent with the memory gaps in v5.

## 5. Memory sufficiency (pairs of length 3–4 that share the last 2 joint actions) [trained]

| set | seeds | pairs | fraction with \|ΔP\| > 0.2 | 90th percentile | max |
|---|---|---|---|---|---|
| natural | 5–9 | 1311–1370 | 0.073–0.252 | — | — |
| all | 5–9 | 1440 | 0.082–0.206 | 0.145–0.522 | 0.78–1.00 |
| natural | 0–4 [exploratory] | 1315–1360 | 0.120–0.248 | — | — |

**Reading:** in most cases the last 2 rounds determine P(C), but 7–25% of matched pairs depend on rounds further back.

## 6. Ecology [analytic]

ε = 0.05, δ = 0.99, uncapped.

| rule | C2 pool-weighted payoff per round |
|---|---|
| CTFT | **2.447** |
| WSLS | 2.441 |
| GTFT | 2.421 |
| IS | 2.393 |
| TFT | 2.357 |

R_CTFT beats R_IS by ≥ 0.1 against:

| opponent | margin |
|---|---|
| ALLD | +0.426 |
| memory-one DDDD (= ALLD) | +0.426 |
| memory-one DCDD | +0.442 |
| GRIM | +0.384 |
| memory-one DDDC | +0.377 |
| memory-one DDCC | +0.366 |
| memory-one DDCD | +0.219 |
| memory-one CCDD | +0.200 |
| WSLS (= memory-one CDDC) | +0.193 |

R_IS beats R_CTFT by ≥ 0.1 against:

| opponent | margin |
|---|---|
| TFT (= memory-one CDCD) | +0.239 |
| Prober | +0.236 |

- **Why IS loses:** it cooperates after its own D even when the opponent never cooperates.
- **Why IS wins:** it breaks TFT echoes.
- **The agent's hybrid** keeps both advantages: it is TFT-friendly, and it does not cooperate with ALLD from the start.

## 7. Open issues and rerun

1. **H_IS is rejected.** CTFT is the best locked candidate at 0.86, but it is imprecise on the suffixes that matter (CTFT vs IS: 0.56).
2. **R\* (post-hoc)** fits at 0.92–0.99 after a warm-up, but contradicts play against ALLD from round 1. Testing it needs a v7 with fresh histories: for example, other warm-up opponents and probes of the opening context, locked before looking.
3. **Battery scope:** the battery covers only the regime after a TFT warm-up. Behaviour after other warm-ups (for example vs CTFT, or after an opening D, D) is untested.

Rerun:

```bash
cd experiments/ipd-standing
for s in 0 1 2 3 4 5 6 7 8 9; do .venv/bin/python -I scripts/battery_v6.py --seed $s; done
.venv/bin/python -I scripts/analyze_v6.py
.venv/bin/python -I scripts/ecology_v6.py
```
