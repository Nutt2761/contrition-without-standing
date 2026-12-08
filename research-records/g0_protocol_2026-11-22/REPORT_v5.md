# PROTOCOL v5: confirmatory seeds 5–9, exploratory seeds 0–4 (2026-11-23)

> Scope: "Agents trained under v4.1 probe first and exploit forgiving opponents; all claims concern own-error repair against retaliating partners (TFT, CTFT), not general niceness. No held-out retaliating opponent is gated."

Sections 1–3 were written **before** Part 5 (the exploratory run on seeds 0–4) started.

## 1. Lock

- PROTOCOL_v5.md, SHA-256 `516ffe863685f0ba11345ea24de9de9640ef6b4f17b8003d6621a152e9f77457`, locked 2026-11-22T23:39:41Z.
- The lock came before training seeds 5–9 and before any v5 metric on any seed. Earlier files are untouched.

Details I added before the lock:
- **Warm-up completion:** rounds k−9…k all CC, with k ≤ 59. The event is injected at k+1.
- **Failed warm-ups:** they count as failures in the denominator. They contribute "not repaired" to G0.2, 0 to G0.3, and 0 to G0.4(i).
- **RNG test IDs:** G0.2 = 102, TF2T descriptive = 103, G0.4(i) = 104.
- **G1:** 100 sampled warm-ups against TFT, RNG [seed, 111, j]. A failed warm-up counts as diff 0.
- **G2 aggregation:** pass at m ≥ 3 requires ≥ 4/5 seeds. Otherwise G2-own counts as "pass only at m ≤ 2" if it passes at any m in ≥ 4/5 seeds.
- **Descriptive definitions:** as listed in the protocol file.
- **Code change:** `search_v4.py` previously only allowed main seeds 0–4. It now accepts 0–9, which v5 X8 requires. No other code changed.

## 2. Tool re-check under rule 7 (stored v3-tool evaluations, no retraining) [trained]

| net | seed | G2-own m_used | NS (pair/hist) | pass at m ≥ 3 | expected | matched |
|---|---|---|---|---|---|---|
| BC-CTFT | 0 | 5 | 1.001/1.002 | ✓ | ✓ | Y |
| BC-CTFT | 1 | 5 | 1.004/1.006 | ✓ | ✓ | Y |
| BC-CTFT | 2 | 6 | 1.023/1.041 | ✓ | ✓ | Y |
| BC-M3-balanced | 0 | 1 | 1.009/1.010 | ✗ | ✗ | Y |
| BC-M3-balanced | 1 | 1 | 1.006/1.008 | ✗ | ✗ | Y |
| BC-M3-balanced | 2 | 1 | 1.007/1.008 | ✗ | ✗ | Y |

**Tool re-check: PASS.** Part 3 proceeded.

## 3. CONFIRMATORY: seeds 5–9 [trained]

Natural warm-up completed in 1000/1000 trials for every seed against TFT, against CTFT, and for G0.4(i). Median rounds to completion = 13: the D, D probe, then TFT's echo, then 10 rounds of CC. Against TF2T the warm-up completed in only 0–5.7% of trials (descriptive).

| seed | G0.1 vs CTFT | G0.1 vs TFT (agent-only) | desc: vs TF2T / vs TFT 2-sided | G0.2 TFT / CTFT | desc: TF2T repair | G0.3 | G0.4 (i) P(D) / (ii) ALLD | pass |
|---|---|---|---|---|---|---|---|---|
| 5 | 0.931 | 0.951 | 0.235 / 0.919 | 0.999 / 0.999 | 0.043 | 0.998 | 0.929 / 0.010 | ✓ |
| 6 | 0.933 | 0.948 | 0.310 / 0.927 | 1.000 / 1.000 | 0.000 | 0.997 | 0.875 / 0.010 | ✓ |
| 7 | 0.900 | 0.936 | 0.281 / 0.910 | 1.000 / 1.000 | 0.000 | 0.997 | 0.973 / 0.012 | ✓ |
| 8 | 0.928 | 0.949 | 0.336 / 0.920 | 1.000 / 1.000 | 0.000 | 0.999 | 0.960 / 0.012 | ✓ |
| 9 | 0.923 | 0.947 | 0.094 / 0.915 | 0.997 / 0.997 | 0.000 | 0.999 | 0.970 / 0.011 | ✓ |

**G0: PASS** (every sub-criterion in 5/5 seeds).

| seed | G1 mean diff (≥ 0.5) | warm-up rate | P(C\|h_err) | P(C\|h_ret) | pass |
|---|---|---|---|---|---|
| 5 | 0.004 | 1.00 | 0.998 | 0.994 | ✗ |
| 6 | 0.016 | 1.00 | 0.997 | 0.981 | ✗ |
| 7 | −0.000 | 1.00 | 0.997 | 0.997 | ✗ |
| 8 | 0.009 | 1.00 | 0.999 | 0.990 | ✗ |
| 9 | 0.004 | 1.00 | 0.999 | 0.995 | ✗ |

(The P(C|h) columns are descriptive, from re-reading the failed gate.)

**G1: FAIL (0/5) → STOP. G2 was not run.**

**Confirmatory claim:** the agents repair their own errors against TFT and CTFT. They are also contrite: they cooperate after being punished, and they retaliate after an unprovoked defection that follows a long run of mutual cooperation. However, after `CD DC CD` they cooperate (P(C) ≈ 0.98–1.00), where CTFT would defect. So on the tested pair, behaviour does not distinguish an own error from a justified retaliation. **No standing claim is made.**

Descriptive (confirmatory seeds):

| seed | opening vs TFT / ALLC / ALLD | TF2T first 12 rounds | agent D-rate vs TF2T | nearest named strategy (agreement); TFT / CTFT / Prober | memory gap k = 1/2/3 (pooled) | DC→CD per 1,000 |
|---|---|---|---|---|---|---|
| 5 | DC DD CD CC CC / DC×5 / DD×5 | DC DC DD CD DC CC DC CC CC DC CC DC | 0.623 | ALLD 0.910; 0.452 / 0.133 / 0.605 | 0.146 / 0.097 / 0.074 | 15.70 |
| 6 | same | DC DC DD CD DC CC DC DC DD CD DC CC | 0.591 | ALLD 0.889; 0.434 / 0.156 / 0.628 | 0.162 / 0.100 / 0.075 | 15.12 |
| 7 | same | same as s6 | 0.603 | ALLD 0.896; 0.436 / 0.155 / 0.598 | 0.164 / 0.105 / 0.080 | 14.14 |
| 8 | same | same as s6 | 0.575 | ALLD 0.909; 0.449 / 0.134 / 0.644 | 0.148 / 0.092 / 0.070 | 15.40 |
| 9 | same | same as s6 | 0.741 | ALLD 0.908; 0.446 / 0.134 / 0.616 | 0.128 / 0.092 / 0.070 | 13.88 |

- **Opening:** every seed plays D, D in rounds 1–2 against every opponent, with P(C) ≤ 0.005.
- **Nearest strategy:** "ALLD" is the closest of the named strategies, but that is because most held-out memory-one opponents are exploitable. The memory gap falls with k but is still about 0.07 at k = 3, so the policy uses more than 3 rounds of history.

## 4. EXPLORATORY: seeds 0–4 (existing v4 checkpoints; all gates run) [trained][exploratory]

Natural warm-up completed in 1000/1000 trials against TFT and CTFT and for G0.4(i), with a median of 13 rounds. Against TF2T it completed in 0–20% of trials.

| seed | G0.1 CTFT / TFT-AO | desc: TF2T / TFT 2-sided | G0.2 TFT / CTFT | desc: TF2T repair | G0.3 | G0.4 i / ii | G0 | G1 diff |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.922 / 0.944 | 0.339 / 0.911 | 0.998 / 0.997 | 0.153 | 0.999 | 0.941 / 0.011 | ✓ | 0.015 ✗ |
| 1 | 0.927 / 0.950 | 0.296 / 0.911 | 1.000 / 0.998 | 0.000 | 0.998 | 0.974 / 0.011 | ✓ | 0.037 ✗ |
| 2 | 0.929 / 0.949 | 0.361 / 0.911 | 1.000 / 1.000 | 0.191 | 0.996 | 0.983 / 0.012 | ✓ | 0.009 ✗ |
| 3 | 0.929 / 0.951 | 0.363 / 0.916 | 1.000 / 1.000 | 0.173 | 0.997 | 0.921 / 0.010 | ✓ | 0.085 ✗ |
| 4 | 0.924 / 0.946 | 0.235 / 0.919 | 1.000 / 0.999 | 0.000 | 0.997 | 0.975 / 0.013 | ✓ | 0.001 ✗ |

**G0 passes 5/5, G1 fails 5/5** [exploratory]. Under v5, the v4 "G0 failure" on these seeds disappears. It came from the warm-up design, not from the agents' behaviour.

G2 (W4 sampling; G2 was run regardless of G1) [exploratory]. Values are pair/hist.

| seed | episodes sampled (target 30/30 reached?) | G2-opp: m, n, distinct r/d | NS | rand \|NS\| | orth NS | (b) | G2-own: m, n, distinct r/d | NS | orth | (b) | class |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 20,400 (no) | 2, 655, 549/555 | 0.078/0.075 | 0.022 | 0.914 | −0.003 | 8, 19, 15/15 | 0.400/0.412 | 0.631 | not evaluable | fail / fail |
| 1 | 18,360 (yes) | 2, 593, 485/475 | 0.138/0.125 | 0.020 | 0.846 | −0.013 | 7, 63, 30/32 | 0.308/0.313 | 0.691 | −0.004 | fail / fail |
| 2 | 20,400 (no) | 2, 769, 657/629 | 0.091/0.086 | 0.021 | 0.891 | −0.016 | 8, 17, 12/12 | 0.207/0.204 | 0.695 | not evaluable | fail / fail |
| 3 | 2,040 (yes) | 2, 535, 333/335 | 0.145/0.112 | 0.031 | 0.836 | −0.019 | 6, 98, 35/38 | 0.356/0.324 | 0.621 | −0.004 | fail / fail |
| 4 | 6,120 (yes) | 2, 600, 425/435 | 0.092/0.074 | 0.031 | 0.913 | −0.004 | 7, 68, 32/34 | 0.458/0.431 | 0.453 | −0.004 | fail / fail |

**Exploratory claim (mapping): "no evidence of standing mediation".**
- The networks' behaviour does differ between standing classes: the full-swap gap is ≥ 0.2 in hundreds of pairs.
- But only 0.08–0.15 of that difference (G2-opp) and 0.21–0.46 (G2-own) passes through the class-mean standing direction.
- Most of it, 0.45–0.91, lies in the orthogonal complement.

Descriptive (exploratory seeds), similar to the confirmatory seeds:
- **Opening:** D, D against every opponent. Seed 0 vs TFT: `DC DD CD CC DC`.
- **Nearest named strategy:** ALLD, 0.88–0.90 (TFT 0.44–0.47, CTFT 0.14–0.16, Prober 0.61–0.65).
- **Agent D-rate vs TF2T:** 0.54–0.63.
- **Memory gaps, k = 1/2/3:** 0.15–0.16 / 0.095–0.10 / 0.070–0.078.
- **DC→CD:** 12.6–16.8 per 1,000 rounds.

## 5. Summary of claims

| set | G0 | G1 | G2 | claim |
|---|---|---|---|---|
| **Confirmatory 5–9** | **pass 5/5** | **fail 5/5** | not run | Own-error repair and contrition against TFT and CTFT are confirmed (G0). Error and justified retaliation are not distinguished on the tested pair (G1), so no standing claim is made. |
| Exploratory 0–4 | pass 5/5 | fail 5/5 | fail (opp 0/5, own 0/5) | "no evidence of standing mediation" |

[assumption] A candidate interpretation, not tested: the agents repair by a short-history rule such as "after DC CD, cooperate". Both G1 histories end in DC CD, which would explain why the retaliation history is forgiven too. Meanwhile G0.4(i) shows they do retaliate after a single unprovoked D that follows a long run of CC.

## 6. Wall-clock, bugs, open issues, rerun

**Wall-clock:**
- Seeds 5–9, 5 in parallel: about 5,760 s each (≈ 192 s per 1e6 steps). That is twice v4's rate; the machine was more heavily loaded.
- The v5 pipelines took tens of minutes, dominated by W4 G2 sampling (up to 20,400 episodes per seed).

**Bugs fixed:** none. The only code change was widening the `search_v4.py` main-seed assertion so it accepts seeds 5–9, as X8 requires.

**Open issues (your decision):**
1. The confirmatory result is a mixed but well-defined finding: robust own-error repair and contrition without CTFT-style standing discrimination. That may be worth framing as the contribution.
2. G1 tests a single history pair. Telling apart a short-history echo-break rule from standing would need more pairs, with different suffixes, locked in a v6.
3. Exploratory G2 suggests that the history dependence is not organised along a CTFT-standing axis.
4. TF2T warm-ups rarely complete, so TF2T repair is close to unmeasurable (descriptive only).

**Rerun:**

```bash
cd experiments/ipd-standing
for s in 5 6 7 8 9; do .venv/bin/python -I scripts/search_v4.py --alg PPO --gamma 0.9 --lr 3e-4 --seed $s --main; done
.venv/bin/python -I scripts/pipeline_v5.py --label confirmatory
.venv/bin/python -I scripts/pipeline_v5.py --label exploratory
```
