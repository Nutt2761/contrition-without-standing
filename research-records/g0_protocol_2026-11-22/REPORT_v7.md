# PROTOCOL v7: R* replication and context gating (2026-11-23)

The confirmatory sections (§1–§5) were written before the exploratory section (§6).

## 1. Lock and the definition of R*

- **Lock:** PROTOCOL_v7.md, SHA-256 `1389568cc4f9b014780c6213006e5aceaac3a485605b230561bcc5d58a5ad2ee`, locked 2026-11-23T01:46:01Z. This was before seeds 10–14 were trained and before any new battery output existed.
- **R\*:** DEFECT iff the last round = (agent C, opponent D) AND the agent's action two rounds back = C; otherwise COOPERATE.
- **Planner's version vs the v6 fit:** R\*_planner and R\*_v6 (the code that produced the 0.92–0.99 fit) were compared on all 340 suffixes. **0 suffixes differ**, and all 6 planner checks hold. A single R\* is therefore used.
- **D_\*/CTFT:** 42 of the 340 suffixes. D_\*/CTFT ∩ natural contains 34–36 per seed, so every confirmatory seed is evaluable.

## 2. H*_main: confirmatory seeds 10–14 [trained]

| seed | natural-set agreement with R\* (≥ 0.90) | \|D_\* ∩ nat\| | R\* on D_\* (≥ 0.80) | CTFT on D_\* (≤ 0.20) | supports |
|---|---|---|---|---|---|
| 10 | 0.955 | 35 | 0.971 | 0.029 | ✓ |
| 11 | 0.961 | 34 | 0.882 | 0.118 | ✓ |
| 12 | 0.965 | 36 | 0.944 | 0.056 | ✓ |
| 13 | 0.997 | 36 | 0.972 | 0.028 | ✓ |
| 14 | 0.972 | 36 | 0.833 | 0.167 | ✓ |

**H*_main: SUPPORTED (5/5).**

## 3. Candidate comparison: seeds 10–14, mean [min, max] [trained]

| rule | natural set | all 340 | D_\*/CTFT ∩ nat | log-lik (all) |
|---|---|---|---|---|
| **R\*** | **0.970 [0.955, 0.997]** | 0.970 | **0.921 [0.833, 0.972]** | **−0.220** |
| CTFT | 0.865 [0.841, 0.887] | 0.864 | 0.079 | −0.676 |
| IS | 0.855 | 0.844 | 0.610 | −0.798 |
| TFT | 0.605 | 0.620 | 0.079 | −1.775 |
| GTFT | 0.605 | 0.620 | 0.079 | −0.569 |
| WSLS | 0.585 | 0.621 | 0.503 | −1.771 |
| ALLD | 0.116 | 0.156 | 0.079 | −3.841 |

## 4. H_ctx: confirmatory seeds 10–14 [trained]

| seed | TFT: R\* / P(C) | CTFT: R\* / P(C) | WSLS: drop | GTFT: R\* / P(C) / drop | ALLD: P(C) | TFT − ALLD | (a) | (b) |
|---|---|---|---|---|---|---|---|---|
| 10 | 0.955 / 0.808 | 0.955 / 0.807 | **1.00** | 0.958 / 0.802 / 0.39 | 0.033 | **0.775** | ✗ | ✓ |
| 11 | 0.961 / 0.835 | 0.961 / 0.835 | **1.00** | 0.961 / 0.814 / 0.38 | 0.000 | **0.835** | ✗ | ✓ |
| 12 | 0.965 / 0.830 | 0.965 / 0.830 | **1.00** | 0.954 / 0.821 / 0.31 | 0.013 | **0.817** | ✗ | ✓ |
| 13 | 0.997 / 0.865 | 0.997 / 0.865 | **1.00** | 0.990 / 0.834 / 0.34 | 0.010 | **0.855** | ✗ | ✓ |
| 14 | 0.972 / 0.831 | 0.972 / 0.832 | **1.00** | 0.965 / 0.816 / 0.39 | 0.040 | **0.791** | ✗ | ✓ |

**(a): NOT SUPPORTED (0/5).**
- **Locked failure cause:** the WSLS context has 0/100 completed warm-ups in every seed, and the locked rule fails any context with no completed warm-ups.
- **Why the WSLS warm-up never completes:** the agent's opening (D, D) puts WSLS into an exploitable cycle, so 10 consecutive CC never occurs.
- **Descriptive only:** after the CTFT and GTFT contexts, R\* agreement is 0.95–0.99. This does not count as a pass.

**(b): SUPPORTED (5/5).**
- After 10 natural rounds against ALLD, mean P(C) over all 340 suffixes is 0.000–0.040, against 0.81–0.87 after TFT.
- R\* agreement after the ALLD context is only 0.08–0.14. The agents do **not** apply R\* after a hostile context.

**Claims (locked mapping):**
- From H*_main: **"agents implement a context-gated one-shot-retaliation repair rule R* (when partner context is reciprocal), not standing".**
- From (b): **"repair policy is gated by inferred opponent type".**
- (a) is not supported, so the reciprocal-context generalisation is shown only for the TFT context (primary) and, descriptively, for CTFT and GTFT.

## 5. Ecology [analytic]

C2 pool-weighted payoff per round:

| rule | payoff |
|---|---|
| CTFT | 2.4469 |
| **R\*** | **2.4428** |
| WSLS | 2.4411 |
| GTFT | 2.4208 |
| IS | 2.3929 |
| TFT | 2.3569 |

Margins of at least 0.1 per round:
- **R\* beats CTFT against:** TFT (+0.245), WSLS (+0.255), Prober (+0.138).
- **CTFT beats R\* against:** ALLD (+0.582), GRIM (+0.523), memory-one DCDC (+0.772), DCDD (+0.619), DDDC (+0.594), DDCC (+0.390), CCDD (+0.278), DDCD (+0.202).

**Reading:** pure R\* is exploitable by unconditional defectors and by GRIM. Gating by context, per (b), lets the agents keep R\*'s advantage against TFT and WSLS without that cost. [assumption] This explains the gating; it was not tested causally.

## 6. EXPLORATORY: seeds 0–9 [exploratory]

R\* was fitted on seeds 5–9, so the H*_main numbers for those seeds are partly circular. Nothing in v7 was changed because of these results.

| measure | seeds 0–9: range |
|---|---|
| R\* agreement, natural set | 0.923–0.986 (all 10 seeds ≥ 0.90) |
| R\* / CTFT agreement on D_\* ∩ natural | 0.806–0.944 / 0.056–0.194 (all 10 meet the H*_main criteria) |
| CTFT / GTFT context: R\* agreement | 0.92–0.99 / 0.91–0.98 |
| GTFT warm-up drop rate | 0.25–0.57 |
| WSLS warm-up drop rate | 1.00 in all 10 seeds, so (a) fails 10/10 |
| ALLD context P(C) | 0.003–0.087 |
| TFT − ALLD | 0.723–0.830, so (b) holds 10/10 |

## 7. Paper-ready table of locked hypotheses

| version | hypothesis | seeds | threshold | result | verdict |
|---|---|---|---|---|---|
| **Confirmatory** | | | | | |
| v5 | G0: own-error repair, contrition, retaliation, no cooperation with ALLD (natural warm-up) | 5–9 | each of G0.1–G0.4 in ≥ 4/5 | repair 0.997–1.000; contrition 0.997–0.999; retaliation 0.88–0.97; ALLD cooperation 0.010–0.012 | **supported (5/5)** |
| v5 | G1: distinguishes own error from justified retaliation (h_err vs h_ret) | 5–9 | mean diff ≥ 0.5 in ≥ 4/5 | diff −0.000 to 0.016 | **not supported (0/5)** |
| v5 | G2: standing mediation | 5–9 | gated on G1 | not run | — |
| v6 | H_IS: image-scoring-self rule | 5–9 | IS ≥ 0.80 and CTFT ≤ 0.20 on D_IS/CTFT ∩ nat, ≥ 4/5 | IS 0.37–0.48, CTFT 0.52–0.63 | **not supported (0/5)** |
| v6 | best locked candidate (descriptive ranking) | 5–9 | ≥ 0.80 on the natural set | CTFT 0.858 (0.84–0.88) | "identified": CTFT closest |
| v7 | H*_main: post-hoc rule R\* replicates on fresh seeds | 10–14 | R\* ≥ 0.90 on nat; R\* ≥ 0.80 and CTFT ≤ 0.20 on D_\* ∩ nat, ≥ 4/5 | 0.955–0.997; 0.83–0.97 / 0.03–0.17 | **supported (5/5)** |
| v7 | H_ctx(a): R\* holds after the CTFT, WSLS and GTFT contexts | 10–14 | ≥ 0.85 in every context, ≥ 4/5 | WSLS context not evaluable (100% drop); CTFT and GTFT 0.95–0.99 | **not supported (0/5)** |
| v7 | H_ctx(b): lower P(C) after an ALLD context | 10–14 | TFT − ALLD ≥ 0.3, ≥ 4/5 | 0.775–0.855 | **supported (5/5)** |
| **Exploratory** | | | | | |
| v5 | G0 / G1 / G2 | 0–4 | as above | G0 pass 5/5; G1 diff 0.001–0.085; G2-opp NS 0.08–0.15, G2-own NS 0.21–0.46 | G0 ✓, G1 ✗, G2: no standing mediation |
| v6 | H_IS | 0–4 | as above | IS 0.38–0.47 | not supported |
| v7 | H*_main / H_ctx(a) / H_ctx(b) | 0–9 | as above | 10/10 / 0/10 / 10/10 | R\* is circular for seeds 5–9 |

Superseded: v4 G0 on seeds 0–4 failed 5/5 only because the warm-up could not be measured (planner design error, see REPORT_v4). v5 X1 corrected this.

**Overall claim for the paper.** PPO-GRU agents trained in the noisy IPD on the C2 pool:
- repair their own errors and are contrite against retaliating partners (TFT, CTFT);
- do not keep CTFT-style standing;
- follow a one-shot-retaliation repair rule R\* after a reciprocal context (TFT; descriptively also CTFT and GTFT), which on the fresh confirmatory seeds 10–14 matches 0.955–0.997 of natural suffixes;
- switch that policy off after a hostile (ALLD) context.

Scope, verbatim from v5: "Agents trained under v4.1 probe first and exploit forgiving opponents; all claims concern own-error repair against retaliating partners (TFT, CTFT), not general niceness. No held-out retaliating opponent is gated."

## 8. Wall-clock, open issues, rerun

**Wall-clock:** seeds 10–14 took about 2,770 s each, 5 in parallel (≈ 92 s per 1e6 steps). The batteries took a few minutes per seed.

**Bugs fixed:** none. The only code change was widening the main-seed assertion to allow seeds 10–14, as v7 §2 requires.

**Open issues:**
1. **The WSLS context was not evaluable by design.** The agent exploits WSLS, so a CC-based warm-up never completes. A future test would need a different WSLS context definition, locked in advance.
2. **GTFT warm-ups drop 31–39%.** That is a selection effect on the GTFT context.
3. **R\* is only tested for L ≤ 4 after a reciprocal warm-up.** How the agent infers opponent type (the gating mechanism) is untested. The exploratory v5 G2 found no linear "standing" direction.
4. **Pure R\* matches CTFT on the C2 pool** (2.443 vs 2.447). That it outperforms CTFT against TFT and WSLS is analytic only, not trained.

Rerun:

```bash
cd experiments/ipd-standing
for s in 10 11 12 13 14; do .venv/bin/python -I scripts/search_v4.py --alg PPO --gamma 0.9 --lr 3e-4 --seed $s --main; done
for s in $(seq 0 14); do .venv/bin/python -I scripts/battery_v6.py --seed $s; .venv/bin/python -I scripts/ctx_v7.py --seed $s; done
.venv/bin/python -I scripts/analyze_v7.py --group confirmatory
.venv/bin/python -I scripts/analyze_v7.py --group exploratory
.venv/bin/python -I scripts/ecology_v7.py
```
