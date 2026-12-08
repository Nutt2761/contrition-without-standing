# Protocol lock and harness validation (2026-11-22)

No neural network was trained, and no threshold was changed after running.

## 1. Part 0: verdict on 2611.23403

**Verdict unchanged (PROCEED). The paper does not trigger the rule.** [read full text]

The agent is a prompted DeepSeek-R1-Distill-Qwen-14B: a transformer, not a trained recurrent agent. The game has no execution noise, and the paper measures no recovery or standing. Its internal analyses are readouts only (forced-continuation logit probes and a Jacobian lens); the only interventions are deletions of chain-of-thought text. Ablating activations is listed only as future work.

## 2. PROTOCOL.md

- **Path:** `research-records/g0_protocol_2026-11-22/PROTOCOL.md`
- **SHA-256:** `943ee19359ef8b65453bd7e575527f4bdad0ea468beb7d34263506a2f368bdb5`
- **Locked:** 2026-11-22T15:50:49Z, recorded in `LOCK.txt` before any harness code ran. The hash was re-checked after the runs and is unchanged.

Details I added (all marked [added] in the file):
- **Hidden size = 64.** REVIEW_TH.md says only that one value will be locked and gives no number.
- **Memory-one vectors:** order (own, opp) = CC, CD, DC, DD; the first round uses p_CC. Held-out vectors are drawn one at a time. The L∞ rejection is checked against every train strategy that has a memory-one form, which excludes CTFT.
- **Held-out pool definitions:** Prober uses the Axelrod-library definition (Li 2011), taken from the docs page via search [read abstract/snippet]. Also defined: TF2T, GRIM, Alternator starting with C.
- **G0 procedures:**
  - Episode counts.
  - A G0.2 warm-up that is not all CC counts as a failure.
  - The G0.2 error is a forced realized D.
  - G0.3 reads the agent's mean P(C) at t0+2.
  - G0.4(ii) uses ε = 0.01 and fixed 50-round episodes.
- **G1:** even/odd episode split for the memory-k fits; LL of a realized action is q = (1−ε)p + ε(1−p); event definitions for the frequency count.
- **G2:** "shift toward donor" is a signed shift; pairs with a donor–recipient gap below 0.05 are excluded.
- **Regression tolerance:** 3·combined SE.

## 3. Regression vs REPORT.md [simulated]

| quantity | REPORT | new | match |
|---|---|---|---|
| B2 cells (16 pairs × rec, loss1, loss2) | — | — | **48/48 Y** |
| rec CTFT–CTFT | 2 | 2 | Y |
| rec WSLS–WSLS | 2 | 2 | Y |
| rec CTFT–TFT | 2 | 2 | Y |
| rec TFT–TFT | never | never | Y |
| rec GTFT–GTFT | 2.995 | 2.998 (SE 0.024) | Y |
| B3 cells (36 pairs × 2 ε × pay, coop) | — | — | **144/144 Y** |

## 4. Harness sanity [simulated]

Each cell shows the min–max over the 5 evaluation seeds.

| policy | G0.1 TFT / TF2T (≥0.80) | G0.2 TFT / TF2T (≥0.80) | G0.3 (≥0.7) | G0.4 P(D) / ALLD coop | G1 diff (≥0.5) | expected | matched |
|---|---|---|---|---|---|---|---|
| CTFT | **0.667–0.694** / 0.97 ✗ | 1.00 / 1.00 ✓ | 1.00 ✓ | 1.00 / 0.02 ✓ | 1.00 ✓ | passes G0 and G1 | **N (G0.1)** |
| WSLS | 0.44–0.46 / 0.47–0.51 ✗ | 0 / 0 ✗ | 1.00 ✓ | 1.00 / 0.49 ✗ | 0.00 ✗ | fails G1 | Y |
| TFT | 0.45–0.47 / 0.97 ✗ | 0 / 1.00 ✗ | 0.00 ✗ | 1.00 / 0.02 ✓ | 0.00 ✗ | fails G0.2 and G0.3 | Y |
| GTFT | 0.905–0.909 / 0.97 ✓ | 0.53–0.60 / 1.00 ✗ | 0.33 ✗ | 0.67 / 0.34 ✗ | 0.00 ✗ | report only | — |
| ALLC | 0.97 / 0.98 ✓ | 1.00 / 1.00 ✓ | 1.00 ✓ | 0.00 / 0.99 ✗ | 0.00 ✗ | fails G0.4 | Y |

Memory-k LL gap (policy LL − fitted memory-k LL, nats/decision, held-out pool, ε = 0.05):

| policy | memory-1 gap | memory-2 gap |
|---|---|---|
| CTFT | 0.049 | 0.020 |
| WSLS, TFT, GTFT, ALLC | ≈ 0 | ≈ 0 |

## 5. Training-distribution frequency of the G1 probe history [simulated]

The agent is a scripted stand-in, playing the train pool at ε = 0.05 over about 104k rounds.

| agent | DC (own error) → CD, per 1,000 rounds | h_ret-type (CD, DC (intended), CD), per 1,000 rounds |
|---|---|---|
| CTFT | 7.67 | 48.0 |
| TFT | 5.91 | 57.0 |
| GTFT | 9.94 | 39.4 |
| WSLS | 0.45 | 2.95 |
| ALLC | 13.7 | 0 |

[assumption] A trained GRU will give different rates. These need re-measuring with the actual agent's rollouts.

## 6. Discrepancies, open issues, rerun

1. **CTFT fails G0.1 against TFT. The expectation was wrong, not the harness.**
   - CTFT repairs only its own errors. When TFT errs, the pair falls into a CD/DC echo that lasts until the next error, which takes up about 28% of rounds.
   - The old vectorized engine gives the same number (0.675 with geometric lengths), and REPORT.md's 200-round CSV gives 0.64.
   - Consequence: under the locked G0.1, an agent that is exactly CTFT fails G0. Passing requires repairing TFT's errors as well, i.e. CTFT plus some generosity. GTFT reaches 0.905.
   - I did not change the threshold. Whether to issue PROTOCOL v2 is your decision.
2. **G1 and G2 target different variables.** [simulated]
   - CTFT tells h_err from h_ret through the **opponent's** standing: (good, good) vs (good, bad). Its own standing is good after both histories.
   - The G2 direction is fit on **own** standing, and `find_pairs` finds 0 own-standing-different pairs within {h_err, h_ret}.
   - Under CTFT, own standing changes the action only when the opponent's standing is bad.
   - So in G2(a), many own-standing pairs will be excluded by the donor-gap rule. The variable behind the G1 effect would then be untested by G2.
3. **G0.3 is not specific to contrition.** WSLS and ALLC also pass it (WSLS via DD→C). It carries meaning only together with G0.2 and G0.4.
4. **The held-out rejection never fired.** 20 of 20 draws were accepted, as expected in 4D at tolerance 0.1.
5. **The CTFT gap of 0.020 nats/decision over memory-2** confirms the harness can detect history use beyond memory-2. Its size against a GRU is not yet known.

Rerun:

```bash
cd experiments/ipd-standing
.venv/bin/python -I scripts/regression.py
.venv/bin/python -I scripts/sanity.py
```

Hash check:

```bash
shasum -a 256 research-records/g0_protocol_2026-11-22/PROTOCOL.md
```
