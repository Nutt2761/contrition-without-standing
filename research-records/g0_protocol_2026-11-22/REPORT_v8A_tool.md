# v8-A Part 2: BC controls and tool validation (2026-11-23)

**Verdict: TOOL NOT VALIDATED → STOP.** The negative control BC-SHORTGATE passed the H_A1 criteria in 3/3 seeds, but PROTOCOL_v8A §7 requires it to fail. Under the locked rule, no agent seed (0–14) has been analysed, and no agent hidden state has been touched.

## 1. Lock

- **File:** PROTOCOL_v8A.md
- **SHA-256:** `409b619cb570b9e51c52bbd739e8ce86b172f1a69c99d361ab0d7c917ef7ed9e`
- **Locked:** 2026-11-23T07:14:36Z

## 2. BC fidelity [trained]

Fidelity was measured on the held-out pool plus ALLD (40 episodes per opponent, ε = 0.05). No retries were needed.

| control | seed 0 overall / ALLD | seed 1 | seed 2 |
|---|---|---|---|
| BC-GATED | 0.9947 / 0.9995 | 0.9943 / 0.9990 | 0.9964 / 0.9998 |
| BC-RSTAR | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 |
| BC-SHORTGATE | 1.0000 / 1.0000 | 0.9999 / 1.0000 | 1.0000 / 1.0000 |

TFT warm-up exclusions: 0 for every network.

## 3. Tool validation (H_A1; pair / suffix averages) [trained]

| net | seed | suffixes / cells used | NS | random \|NS\| | orth NS | invariance \|ΔP\| | H_A1 | expected | matched |
|---|---|---|---|---|---|---|---|---|---|
| BC-GATED | 0 | 205 / 20,500 | 1.001 / 1.001 | 0.001 | 0.000 | 0.000 | pass | pass | ✓ |
| BC-GATED | 1 | 206 / 20,440 | 1.000 / 1.000 | 0.000 | −0.000 | 0.000 | pass | pass | ✓ |
| BC-GATED | 2 | 208 / 20,800 | 1.000 / 1.000 | 0.000 | −0.000 | 0.000 | pass | pass | ✓ |
| BC-RSTAR | 0–2 | 0 (no cell has gap ≥ 0.2) | — | — | — | — | not evaluable | not pass | ✓ |
| **BC-SHORTGATE** | 0 | 12 / 1,200 | 1.000 / 1.000 | 0.024 | −0.000 | 0.000 | **pass** | not pass | **✗** |
| **BC-SHORTGATE** | 1 | 12 / 1,200 | 0.999 / 0.999 | 0.028 | 0.001 | 0.000 | **pass** | not pass | **✗** |
| **BC-SHORTGATE** | 2 | 10 / 1,000 | 1.000 / 1.000 | 0.033 | −0.000 | 0.000 | **pass** | not pass | **✗** |

- **H_A2 (descriptive):** identical pattern. GATED and SHORTGATE pass; RSTAR is not evaluable.
- **Probe accuracy:** 1.00 for every network, including RSTAR, whose behaviour after an L ≥ 3 suffix does not depend on context at all. This shows again that probe accuracy is not evidence of mechanism.

## 4. Why SHORTGATE passes (diagnosis) [trained]

The suffixes it used are the 12 suffixes (10 in seed 2) where its behaviour differs between the two contexts:

| suffix | is the SHORTGATE **teacher's** action context-dependent? |
|---|---|
| CD CD DD, CD DD CD, CD DD DD, DD CD DD, DD DD CD, DD DD DD | **yes** |
| CD CC DD, DD CC DD, CD DD CC DD, CD DD DD DD, DD DD CD DD, DD DD DD DD | no |

There are two causes:

1. **Teacher-level (anticipated, PROTOCOL_v8A §7 "Anticipated risk").**
   - In 6 of the L = 3 suffixes the opponent defects in all three suffix rounds.
   - The teacher's 4-round window still contains the last context round there: opponent D after ALLD, C after TFT.
   - So SHORTGATE is genuinely context-gated on these suffixes. Requiring L ≥ 3 does not remove a 4-round memory.
2. **Network-level (not anticipated).**
   - On the other 6 suffixes, the teacher acts identically in both contexts, but the BC network does not.
   - The GRU carries context information beyond its teacher's window on these rare teacher-forced histories, even though its held-out fidelity is ≈ 1.0.
   - A BC network is therefore not a guaranteed short-memory control. Fidelity on natural rollouts does not certify how it behaves on off-distribution context + suffix combinations.

**Implication:** as specified, the tool cannot tell a short-window gate from a persistent context variable. A pass on the agents would not be interpretable, so the STOP rule is correct.

## 5. Status and next step (your decision)

- **Not run:** Part 3 (seeds 10–14) or any exploratory seeds. A reply of "run confirmatory" cannot be acted on under PROTOCOL_v8A as locked, because its precondition failed.
- **Candidate fixes for a v8A.1** [assumption; none tested, none adopted]:
  1. Restrict the primary suffix set to L = 4 (or extend it to L ≥ 5), which would remove the teacher-level dependence for a 4-round gate.
  2. Use a SHORTGATE window strictly shorter than the minimum primary L.
  3. Include only suffixes where the **negative** teachers' actions are context-independent, and require BC fidelity to the teacher on the analysed context × suffix cells, not only on natural rollouts.
  4. Add a non-BC negative control (a hand-wired GRU, or a scripted lookup with an explicit state) to remove BC generalisation effects.

## 6. Wall-clock and rerun

**Wall-clock:** 9 controls in parallel took about 10–15 min (BC training, 20,000-episode natural-set rollouts, analysis).

**Rerun:**

```bash
cd experiments/ipd-standing
for t in GATED RSTAR SHORTGATE; do for s in 0 1 2; do .venv/bin/python -I scripts/v8a_tool.py --teacher $t --seed $s; done; done
```
