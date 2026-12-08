# Supplementary Material

**Paper:** "Contrition Without Standing: A Three-Level Analysis of Error Repair in Learned Iterated Prisoner's Dilemma Agents".

Every number below is copied from the locked reports in `research-records/g0_protocol_2026-11-22/`. Their sources are traced in `paper/NUMBERS.md`.

**Labels used here:**
- [confirmatory]: pre-specified and run on fresh seeds.
- [exploratory]: run on seeds not reserved for confirmation.
- [post hoc]: defined after the data were seen.
- [analytic]: exact computation, no trained network involved.
- [POST-HOC] in S7: computed after an internal mock review, from `research-records/g0_protocol_2026-11-22/REPORT_posthoc_review.md` and `experiments/ipd-standing/results/posthoc_review_{A,B,C,D}.json`; not part of any locked verdict.

---

## S1. Protocol locks (from LOCK.txt)

Each SHA-256 and UTC time was recorded locally before the analyses that the file governs. The protocols were not registered with a third party, so lock times are self-reported.

| file | SHA-256 | locked (UTC) | recorded before |
|---|---|---|---|
| PROTOCOL.md (v1) | 943ee19359ef8b65453bd7e575527f4bdad0ea468beb7d34263506a2f368bdb5 | 2026-11-22T15:50:49Z | any harness code |
| PROTOCOL_v2.md | 3e653508bdbe1d607713f6d5471b91715c61f73c93813e4a9ebd866498bec757 | 2026-11-22T16:02:27Z | BC training, A2C pilot |
| PROTOCOL_v2.1.md | 947955bfed96e8486d4bcc7ed4ab1c6551a2180aefdd5291fd1f2e8b74eed040 | 2026-11-22T16:07:52Z | re-pilot (seed 98) |
| PROTOCOL_v3.md | 5195fbfcfdb78ad8b8806be05cc8853ffbb9869b7c7f558ee80ed6192a46ec12 | 2026-11-22T16:18:49Z | diagnostics, tool re-validation, pilots |
| PROTOCOL_v4.md | 4ae16b6408cb1b312d0c7505a774d127f10f0c52125c35277c6ded3da07892ec | 2026-11-22T16:37:31Z | engineering search |
| v4.1 entry (PPO, γ = 0.9, lr = 3e-4) | (entry in LOCK.txt) | 2026-11-22T17:59:32Z | main seeds 0–4 |
| PROTOCOL_v5.md | 516ffe863685f0ba11345ea24de9de9640ef6b4f17b8003d6621a152e9f77457 | 2026-11-22T23:39:41Z | seeds 5–9; any v5 metric |
| PROTOCOL_v6.md | e29d5c6e73fa58607f84ab0aaf934b8cbab3064b009d149249aeecfe2512f276 | 2026-11-23T01:34:24Z | any battery output |
| PROTOCOL_v7.md | 1389568cc4f9b014780c6213006e5aceaac3a485605b230561bcc5d58a5ad2ee | 2026-11-23T01:46:01Z | seeds 10–14; new battery output |
| GATE0_v8.md | fb3fead61ca249ef85ad6adace56a905a4c04f11875978781a5842985c5238ff | 2026-11-23T04:48:54Z | any Gate 0 computation |
| PROTOCOL_v8A.md | 409b619cb570b9e51c52bbd739e8ce86b172f1a69c99d361ab0d7c917ef7ed9e | 2026-11-23T07:14:36Z | any agent hidden state; BC controls |
| PROTOCOL_v8A1.md | 82a0b5adb75d7ab152902faf01523dc96d8745b6311b728d04e7aca1e31567b0 | 2026-11-23T07:47:01Z | re-validation; any agent hidden state |
| PROTOCOL_v8A2.md | d7c91e9241c6f32729f6924897d6ba1dee926f4359a7725b3c3f430da8b7e3e7 | 2026-11-23T08:04:27Z | any v8-A2 computation |
| PROTOCOL_v8A21.md | d519de709f7bb72fc2bd5d410a96b3fdd48ccabff5af92dcfc4eb170afb76ae2 | 2026-11-24T01:49:08Z | re-validation; any agent state under v8-A2 |

Agent hidden states for v8-A were analysed only after the user's explicit "run confirmatory" go-ahead. This happened twice: after the v8-A.1 tool passed, and after the v8-A2.1 tool passed. In each case the confirmatory results (seeds 10–14) were written before the exploratory seeds 0–9 were run.

## S2. Protocol history in full

1. **v1, G0.1 was mis-specified.**
   - A pure CTFT agent failed the original G0.1 (mutual CC vs TFT with noise on both players: 0.667–0.694), because CTFT repairs its own errors but not the partner's.
   - v2 replaced G0.1 before any network was trained. The partner-noise condition was kept as a descriptive measure.
2. **v1, the CTFT standing rule omitted the "was good" clause.** v2 corrected it to Boyd's rule. The G1 predictions are unchanged.
3. **v2, the G2-own tool was degenerate.** It collapsed onto a single own-bad history, so BC-CTFT validation failed in 1/3 seeds. v3 added diversity requirements, per-history caps and the NS measure.
4. **v2–v3, the A2C learner failed health** (reward vs TFT ≥ 2.5 and vs ALLD ≤ 1.2).
   - Both pre-declared learning rates and three configurations failed.
   - v4 ran a bounded search with value normalisation. Its health criteria were changed after the pilots had been seen, but they were anchored to analytic reference payoffs and made stricter (an entropy criterion was added).
   - The opponent pool was not searched. The selected configuration was confirmed on two fresh engineering seeds.
5. **v4, the warm-up assumed a nice opener.**
   - The trained agents open with (D, D), so 1000/1000 warm-ups failed and G0 "failed" on seeds 0–4. This was a planner design error, not a behavioural result.
   - v5 introduced the natural warm-up, re-designated seeds 0–4 as exploratory and trained fresh seeds 5–9. v5 also fixed the scope statement: *"Agents trained under v4.1 probe first and exploit forgiving opponents; all claims concern own-error repair against retaliating partners (TFT, CTFT), not general niceness. No held-out retaliating opponent is gated."*
6. **v7, the WSLS context could not be evaluated.** The agents' (D, D) opening drives WSLS into an exploitable cycle, so its warm-up (10 consecutive CC) never occurs. H_ctx(a) is reported as a locked failure.
7. **v8 Gate 0 failed** (analytic), so the planned training study v8-B was not run.
8. **v8-A tool validation failed.** BC-SHORTGATE passed H_A1 (S4.2). v8-A.1 changed the primary suffix set to length 4, added the breadth criterion and added the SHIFT-4 control. It was locked before any agent state was analysed.
9. **v8-A2 tool validation failed** (S4.4). v8-A2.1 changed the design to open-loop contexts and per-suffix widths, rebuilt LATCH and added COUNTER-SOFT. It was declared the final attempt on that question and passed.

## S3. Boerlijst et al. (1997) definitions and comparison [post hoc]

States are (move, standing) pairs: C, Dg (a defection after which the player is still in good standing) and Db (a defection after which it is in bad standing). The 8 reachable joint states are ordered (C,C), (C,Dg), (C,Db), (Dg,C), (Dg,Db), (Db,C), (Db,Dg), (Db,Db). A strategy is a vector q of cooperation probabilities over these states.

| strategy | definition in [2] | relation to our rules |
|---|---|---|
| standing | identical to our Boyd rule | — |
| cTFT | q = (1,1,0,1,0,1,1,1) | our R_CTFT |
| Pavlov | q = (1,0,0,0,1,0,1,1) | our WSLS |
| Remorse | "cooperates only if it is in bad standing, or if both players had cooperated in the previous round"; q = (1,0,0,0,0,1,1,1) | implemented post hoc |
| Prudent Pavlov | a private defection tag instead of standing; after any defection, cooperation resumes only after two rounds of mutual defection | implemented post hoc; reproduces the self-play sequence in [2] |

| strategy | suffixes (of 340) on which it differs from R\* | agents' agreement, natural set (seeds 10–14) | agents' agreement on the R\*/CTFT disagreement set |
|---|---|---|---|
| CTFT | 42 | 0.841–0.887 | 0.028–0.167 |
| Remorse | 84 | 0.723–0.754 | 0.028–0.167 |
| Pavlov | 127 | 0.570–0.599 | — |
| Prudent Pavlov | 169 | 0.444–0.468 | 0.139–0.278 |

**Axelrod-Python v4.14.0** [post hoc]: of the 243 strategies, the 155 deterministic ones were evaluated. None is within 5 differences of R\* on the 340 suffixes; the closest has 38 differences. The 88 stochastic strategies were not checked.

## S4. Tool validation in full

### S4.1 G2 standing tool (v3 rules; BC controls) [confirmatory tool check]

| network | G2-opp | G2-own (m_used) | expected | matched |
|---|---|---|---|---|
| BC-CTFT s0–2 | NS 1.001–1.004; \|controls\| ≤ 0.004 | NS 1.001–1.023 (m = 5, 5, 6) | pass both | yes (3/3) |
| BC-WSLS s0–2 | not evaluable (no pair with gap ≥ 0.2) | not evaluable | no standing | yes |
| BC-GTFT s0–2 | not evaluable | not evaluable | no standing | yes |
| BC-M3-balanced s0–2 | NS 1.000–1.002 | passes only at m = 1 | not a pass at m ≥ 3 | yes |

Notes on these controls:
- **Fidelity:** BC fidelity was 1.000 for every BC network. The memory-3 lookup agrees with CTFT on 99.93% of training-distribution steps.
- **BC-M3 is a faithful lookup:** it agrees with M3 on all 286 held-out disagreement states and with CTFT on none.

### S4.2 v8-A first design (failed)

| control | seeds | usable suffixes | NS | expected | result |
|---|---|---|---|---|---|
| BC-GATED | 0–2 | 205–208 | 1.00 | pass | pass |
| BC-RSTAR | 0–2 | 0 | — | not pass | not evaluable |
| BC-SHORTGATE | 0–2 | 10–12 | 1.00 | not pass | **pass (failure of the tool)** |

**Diagnosis.** In 6 of SHORTGATE's 12 usable suffixes, the teacher's 4-round window still saw the last context round. In the other 6, the teacher acts identically in both contexts but the BC network does not: it carries context beyond its teacher's window.

### S4.3 v8-A.1 (validated)

Primary set: natural length-4 suffixes. Pass/fail also requires breadth ≥ 0.50.

| control | seed | analysed | usable / cells | breadth | NS | random \|NS\| | orth NS | invariance | teacher context-dependent cells | fidelity on analysed cells | H_A1 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| BC-GATED | 0 | 183 | 149 / 14,900 | 0.814 | 1.001 | 0.001 | 0.000 | 0.000 | 15,400/18,300 | 0.969 | pass |
| BC-GATED | 1 | 178 | 150 / 14,840 | 0.843 | 1.000 | 0.000 | −0.000 | 0.000 | 15,100/17,800 | 0.976 | pass |
| BC-GATED | 2 | 179 | 152 / 15,200 | 0.849 | 1.001 | 0.000 | −0.000 | 0.000 | 15,200/17,900 | 1.000 | pass |
| BC-RSTAR | 0–2 | 151 | 0 | 0 | — | — | — | — | 0/15,100 | 1.000 | not evaluable |
| BC-SHORTGATE | 0–2 | 159–161 | 4 / 400 | 0.025 | 1.00 | 0.06–0.08 | 0.00 | 0.000 | 0 | 0.994 | fail (breadth) |
| SHIFT-4 (constructed) | 0–2 | 156–158 | 0 | 0 | — | — | — | — | 0 | 1.000 | not evaluable |

Probe accuracy for context was 1.00 for every control, including BC-RSTAR and SHIFT-4.

### S4.4 v8-A2 first design (failed) and v8-A2.1 (validated)

| design | control | seed | f_mid | ρ | H_B1 | w (v8-A2) or median per-suffix w (v8-A2.1) | H_B2 | expected | matched |
|---|---|---|---|---|---|---|---|---|---|
| v8-A2 | LATCH | 0 / 1 / 2 | 0.113 / 0.081 / 0.116 | 1.00 | INT / SW / INT | 0.004 | SW | SW/SW | 1/3 |
| v8-A2 | COUNTER | 0–2 | 0.200–0.231 | 1.00 | INT | 0.810–0.848 | GR | GR/SW | 0/3 |
| v8-A2.1 | LATCH | 0–2 | 0.000 | 1.00 | SW | 0.004 (n = 101) | SW | SW/SW | 3/3 |
| v8-A2.1 | COUNTER | 0–2 | 0.720 | 1.00 | GR | 0.004 (n = 147–148) | SW | GR/SW | 3/3 |
| v8-A2.1 | COUNTER-SOFT | 0–2 | 0.720 | 1.00 | GR | ≥ 43.9 (grid edge; n = 214–215) | GR | GR/GR | 3/3 |

**Why the first design failed:**
1. **Closed-loop feedback.** COUNTER's gate made it defect, and the TFT-q opponent copied that defection, so a graded latent produced mostly hostile end states (83/100 at q = 0.5).
2. **Averaging across suffixes.** Averaging P(C) over suffixes turned per-suffix hard thresholds into a gradual curve.
3. **Recent history in s.** The coordinate s also contained recent-history components.

The **B3 projection descriptive** was degenerate for all v8-A2.1 controls, because their latent is correlated with recent opponent moves.

## S5. Exploratory results [exploratory]

| test | seeds | result |
|---|---|---|
| G0 (v5) | 0–4 | 5/5 pass |
| G1 (v5) | 0–4 | diff 0.001–0.085 (0/5) |
| G2 standing (v5) | 0–4 | G2-opp NS 0.08–0.15; G2-own NS 0.21–0.46; orthogonal 0.45–0.91; "no evidence of standing mediation" |
| H_IS (v6) | 0–4 | IS 0.38–0.47 (not supported) |
| H\*_main / H_ctx(a) / H_ctx(b) (v7) | 0–9 | 10/10 / 0/10 / 10/10 (R\* is circular for seeds 5–9) |
| H_A1 and H_A2 (v8-A.1) | 0–9 | 10/10 each; NS 0.999–1.002; breadth 0.818–0.925; random \|NS\| 0.017–0.037; orth −0.015 to 0.000; invariance ≤ 0.008 |
| v8-A2.1 | 0–9 | GRADED/SWITCH 10/10; f_mid 0.817–0.933; median w 0.097–0.169; max P(C) over r 0.06–0.26; f_mid after projection 0.021–0.307 |

Probes decode variables the networks do not use:
- **BC-WSLS:** own standing 0.96 (majority-class base rate 0.67); opponent standing 0.93–0.94 (base rate 0.65).
- **BC-GTFT:** own standing 0.98 (base rate 0.95); opponent standing 0.986 (base rate 0.55).

Memory:
- The log-likelihood gaps to the best memory-k fit stayed positive at k = 3 (0.070–0.080 nats/decision, seeds 5–9).
- In 7–25% of natural suffix pairs that share their last two rounds, P(C) differs by more than 0.2.

## S6. Descriptive details

**S6.1 Mean P(C) by the last two rounds (seeds 5–9, v6).**

| last two rounds | mean P(C) |
|---|---|
| CC CD | 0.06 |
| CD CD | 0.12 |
| DD CD | 0.79 |
| DC CD | 0.87 |
| any window ending in DD | ≥ 0.998 |

**S6.2 Gate 0: the 15 opponents with the largest Δ_o** [analytic]. Only these rows are shown.

| opponent (q over the 8 states) | Δ_o | V(CTFT\|o) | V(R\*\|o) | o's cooperation vs CTFT |
|---|---|---|---|---|
| q00000001 | 0.147 | 1.094 | 0.514 | 0.053 |
| q10110000 | 0.132 | 1.541 | 1.665 | 0.264 |
| q10000001 | 0.121 | 1.383 | 1.290 | 0.193 |
| q00110000 | 0.108 | 1.089 | 0.507 | 0.050 |
| q00010001 | 0.098 | 1.094 | 0.515 | 0.053 |
| q10100000 | 0.096 | 1.526 | 1.636 | 0.257 |
| q00010000 | 0.094 | 1.089 | 0.507 | 0.050 |
| q00110010 | 0.066 | 1.924 | 1.306 | 0.332 |
| q01100100 | 0.061 | 2.394 | 2.468 | 0.562 |
| q10110100 | 0.060 | 2.606 | 2.896 | 0.694 |
| q10110110 | 0.060 | 2.755 | 2.902 | 0.755 |
| q00110100 | 0.059 | 2.143 | 1.941 | 0.406 |
| q00100001 | 0.058 | 1.095 | 0.515 | 0.053 |
| q01100010 | 0.058 | 2.189 | 1.385 | 0.483 |
| q11000001 | 0.058 | 2.057 | 1.468 | 0.403 |

Sensitivity: the pool advantage was 0 for every K ∈ {1, 2, 3, 4} and every added weight of 20%, 40% or 60%. That is because no opponent was standing-favouring.

**S6.3 v8-A.1 geometry and descriptives (seeds 10–14)** [post hoc / descriptive]

| seed | fraction of each pair difference along d (mean / min) | between-context distance | within-context spread (TFT / ALLD) | NS at k = 1/2/4/8 | NS at suffix step 1 / 2 |
|---|---|---|---|---|---|
| 10 | 0.998 / 0.986 | 5.64 | 0.13 / 0.07 | 1.00 | 0.997 / 0.987 |
| 11 | 1.000 / 1.000 | 6.09 | 0.00 / 0.00 | 1.00 | 0.988 / 0.975 |
| 12 | 1.000 / 0.997 | 6.21 | 0.05 / 0.01 | 1.00 | 0.937 / 0.960 |
| 13 | 0.999 / 0.997 | 6.74 | 0.23 / 0.01 | 1.00 | 0.991 / 0.977 |
| 14 | 1.000 / 0.996 | 6.56 | 0.03 / 0.02 | 1.00 | 1.014 / 1.019 |

**S6.4 v8-A2.1 per seed (seeds 10–14)** [confirmatory labels; descriptive columns]

| seed | f_mid | ρ | median w [IQR], n | mean s at r = 0 / 1 | f_mid after projection | relaxation final s: CC / DD |
|---|---|---|---|---|---|---|
| 10 | 0.709 | 1.000 | 0.119 [0.094, 0.159], 175 | 0.13 / 0.83 | 0.047 | ≤ 0.06 / ≥ 0.95 |
| 11 | 0.837 | 1.000 | 0.101 [0.077, 0.140], 181 | 0.21 / 0.94 | 0.287 | ≤ 0.21 / ≥ 0.79 |
| 12 | 0.896 | 0.973 | 0.114 [0.084, 0.147], 181 | 0.25 / 0.90 | 0.259 | ≤ 0.17 / ≥ 1.01 |
| 13 | 0.904 | 1.000 | 0.081 [0.067, 0.106], 186 | 0.28 / 0.85 | 0.041 | ≤ 0.31 / ≥ 0.95 |
| 14 | 0.871 | 0.918 | 0.128 [0.084, 0.194], 177 | 0.31 / 0.85 | 0.193 | ≤ 0.36 / ≥ 0.98 |

Mean P(C) after the open-loop contexts was 0.00–0.14 at every r in every confirmatory seed.

## S7. Additional analytic checks [POST-HOC]

No training, no new rollouts and no new locked hypotheses. The chain code of Gate 0 was reused unchanged. Regression check (δ = 0.99, ε = 0.05): CTFT 2.44688 and R\* 2.44277 on C2, matching the earlier values within 10⁻³.

### S7.1 Exact objective used by Gate 0 and S7.2–S7.4, and how PPO differs

- Per-round payoff u(own, opp) with T = 5, R = 3, P = 1, S = 0 on *realised* moves; each intended move is flipped independently with probability ε (both players).
- Initial state: a point mass at the joint state reached after 10 noise-free CC rounds (e.g. memory-two history CC,CC; CTFT standings good/good). Noise applies from the first evaluated round, t = 0.
- Value:

  V(π|o) = (1 − δ) Σ_{t≥0} δ^t E[u_t] = (1 − δ) [(I − δM)⁻¹ r]_{x0},

  computed exactly on the reachable product chain. The pool value is Σ_o w_o V(π|o) with the C2 weights (TFT, CTFT, WSLS, GTFT 0.175 each; ALLD 0.10; ALLC 0.05; 20 random memory-one opponents 0.0075 each).
- PPO instead: episodes start at round 0 with no warm-up; length L ~ Geometric(1 − 0.99), truncated at 300; returns discounted with γ = 0.9 (bootstrap 0 at natural ends, critic value only at truncation); GAE λ = 0.95; rewards /5 with a running-normalised critic. Its objective is approximately E Σ_{t<L} γ^t u_t, i.e. a per-round discount γ·δ = 0.891 from round 0 (ignoring truncation), estimated through a biased (λ < 1) critic. Neither analytic δ matches it; δ = 0.90 is the closer.

### S7.2 Pool-level Gate 0 on C2

| | δ = 0.99 | δ = 0.90 |
|---|---|---|
| best of 65,536 memory-two policies | 2.6459 | 2.6268 |
| best over S (CTFT + 256 standing strategies) | 2.5705 (q11000011) | 2.5985 (q11000011) |
| gap best_S − best_M2 | −0.0755 | −0.0282 |
| R\*: V / rank among 65,536 / below best M2 | 2.4428 / 7,153 / 0.2032 | 2.4592 / 20,050 / 0.1676 |
| CTFT: V / rank among 257 S / below best S | 2.4469 / 27 / 0.1236 | 2.5112 / 39 / 0.0873 |
| TFT-ATFT: V / rank among 65,536 | 2.4808 / 3,373 | 2.5343 / 3,150 |

The arg-max memory-two policy is unique at both δ (C at CC|CC, CD|CC, CD|DC, DC|CD, DC|DD at δ = 0.99; C at CD|CC, CD|DC, DC|DD at δ = 0.90, where `xy|zw` = own x, opponent y at t−2, then own z, opponent w at t−1).

### S7.3 Discount sensitivity, δ = 0.90 (per-opponent Gate 0, same 283 opponents)

| | δ = 0.99 | δ = 0.90 |
|---|---|---|
| deterministic memory-one: max Δ | 0.000 | 0.000 |
| standing q-strategies: max Δ / mean Δ | 0.147 / 0.013 | 0.068 / 0.009 |
| named strategies: max Δ | 0.0036 (CTFT) | 0.0027 (CTFT) |
| cooperable opponents: n / max Δ | 156 / 0.061 | 179 / 0.068 |
| Δ ≥ 0.10 / Δ ≥ 0.05 | 4 / 17 | 0 / 5 |
| standing-favouring opponents | 0 | 0 |
| Σ_o w_o max(0, Δ_o) on C2 | 0.0006 | 0.0005 |

### S7.4 Monte Carlo cross-check of the exact values

Independent vectorised simulator (not the chain code); same start state; geometric episode length; estimate (1 − δ) × sum of realised payoffs (unbiased for V). Strategies CTFT, R\*, TFT, WSLS, GTFT, TFT-ATFT; opponents TFT, WSLS, GTFT, ALLD, one random memory-one opponent; δ ∈ {0.90, 0.99} × ε ∈ {0.01, 0.05}.

| run | cells | episodes per cell | 95% CI coverage | outside CI | max \|MC − exact\| |
|---|---|---|---|---|---|
| first run | 120 | 20,000 | 0.917 | 10 | 0.057 (max \|z\| 3.01) |
| re-run of the 10 outlying cells, fresh seeds | 10 | 200,000 | 1.000 | 0 | 0.0064 (max \|z\| 1.47) |

Both runs are reported; the first run's coverage is below the nominal 95%, and the re-run shows the outlying cells converge to the exact values.

### S7.5 TFT-ATFT (Yi, Baek & Choi [39]) vs R\*

TFT-ATFT is implemented from Table 1 of arXiv:1610.07406v1 (journal version not checked); it reproduces the paper's own-error path. R\* matches the locked rule on all 340 suffixes.

- Memory-two states where they differ: 5 of 16; TFT-ATFT defects and R\* cooperates in all five.
- Battery suffixes where they differ: 106 of 340 (26 of them in D\*).

| seed | natural suffixes / of which differ | TFT-ATFT: natural / all 340 / differ-set ∩ natural | R\*: natural / differ-set ∩ natural |
|---|---|---|---|
| 10 | 289 / 96 | 0.637 / 0.650 / 0.021 | 0.955 / 0.979 |
| 11 | 281 / 93 | 0.644 / 0.665 / 0.022 | 0.961 / 0.978 |
| 12 | 284 / 94 | 0.641 / 0.659 / 0.011 | 0.965 / 0.989 |
| 13 | 286 / 94 | 0.668 / 0.685 / 0.000 | 0.997 / 1.000 |
| 14 | 284 / 94 | 0.648 / 0.668 / 0.011 | 0.972 / 0.989 |

## S8. Methods details

### S8.1 Warm-up retention per seed and opponent

Battery and context warm-ups (v7; 100 per context; reciprocator contexts end at the first 10 consecutive CC within 60 rounds; the ALLD context is 10 natural rounds with no CC requirement). Retained / dropped:

| seed | TFT | CTFT | WSLS | GTFT | ALLD |
|---|---|---|---|---|---|
| 10 | 100 / 0 | 100 / 0 | 0 / 100 | 61 / 39 | 100 / 0 |
| 11 | 100 / 0 | 100 / 0 | 0 / 100 | 62 / 38 | 100 / 0 |
| 12 | 100 / 0 | 100 / 0 | 0 / 100 | 69 / 31 | 100 / 0 |
| 13 | 100 / 0 | 100 / 0 | 0 / 100 | 66 / 34 | 100 / 0 |
| 14 | 100 / 0 | 100 / 0 | 0 / 100 | 61 / 39 | 100 / 0 |

Selection bias: a context's statistics use only its retained warm-ups. For GTFT (31–39% dropped), the retained contexts are those in which GTFT's play reached 10 consecutive CC, so the GTFT-context results are conditional on that selection (REPORT_v7 calls this a selection effect) and are reported descriptively only. WSLS (100% dropped) contributes no data.

G0 warm-ups (v5, seeds 5–9; 1,000 trials each; failed warm-ups count as failures): TFT, CTFT and the G0.4(i) TFT warm-up completed in 1000/1000 trials per seed (median 13 rounds); the descriptive TF2T warm-up completed in 5.7% (seed 5) and 0% (seeds 6–9). The v6 battery warm-ups against TFT completed 100/100 in every seed.

### S8.2 Agreement, log-likelihood and the natural set

- **Agent action** for a suffix: C iff the mean P(C) over the (retained) warm-ups is ≥ 0.5.
- **Agreement:** the unweighted fraction of suffixes in a set on which a rule's action equals the agent's action. Every suffix has weight 1; suffixes are not weighted by natural frequency.
- **Log-likelihood** (Table 2): mean over the 340 suffixes (unweighted) of p·log q + (1 − p)·log(1 − q), where p is the agent's mean P(C) and q = (1 − ε_fit)·r + ε_fit·(1 − r), with r the rule's P(C) (0/1 for deterministic rules; 1 or 1/3 for GTFT) and ε_fit = 0.01. The smoothing bounds q to [0.01, 0.99], so no log(0) occurs.
- **Natural set:** a suffix is natural for a seed if its exact last-L window occurs at least 10 times per 10⁵ rounds (one per 10⁴) in that agent's own rollouts: 20,000 episodes against opponents drawn from the C2 weights, ε = 0.05 on both players, geometric length (δ = 0.99, uncapped). Every window followed by an agent decision is counted, including windows starting at round 0. The natural set held 281–289 of 340 suffixes per seed (seeds 10–14; 284–289 for seeds 5–9).
