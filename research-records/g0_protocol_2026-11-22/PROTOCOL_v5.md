# PROTOCOL v5 (LOCKED)

v5 = v4.1 except for the items below. v4.1 is `PROTOCOL_v4.md` (SHA-256 `4ae16b64…92ec`) plus the v4.1 entry in `LOCK.txt`, which selects PPO with γ = 0.9 and lr = 3e-4.

Earlier files are unchanged. This file was locked before seeds 5–9 were trained and before any v5 metric was computed on any seed.

- **[given]** marks text from the requester's v5 specification.
- **[added]** marks implementation details I fixed before locking.

## Scope statement [given, verbatim]

"Agents trained under v4.1 probe first and exploit forgiving opponents; all claims concern own-error repair against retaliating partners (TFT, CTFT), not general niceness. No held-out retaliating opponent is gated."

## CHANGELOG

| id | change | trigger |
|---|---|---|
| X1 | Natural warm-up replaces the round-1 warm-up in G0.2, G0.3, G0.4(i) and the G1 prefix | v4: the agents open with D, D, so 1000/1000 warm-ups failed and those criteria could not be measured (a planner design error) |
| X2 | G0.1 gate = vs CTFT (two-sided) and vs TFT (agent-only); TF2T and two-sided TFT become descriptive | v4 behaviour on seeds 0–4 |
| X3 | G0.2 opponents = TFT and CTFT; TF2T becomes descriptive | same |
| X4 | G0.4(i) opponent = TFT with one injected opponent error | same |
| X5 | G1 prefix = natural warm-up vs TFT | X1 |
| X6 | G2-own counts as a pass only at m_used ≥ 3; new claim mapping | BC-M3: m_used separates a short lookup from standing |
| X7 | Tool re-check under X6 | X6 |
| X8 | Seeds: confirmatory 5–9 (fresh); exploratory 0–4 (existing checkpoints) | the v5 changes were partly motivated by the behaviour of seeds 0–4 |

## X1. Natural warm-up [given]

- The agent plays noise-free against the specified opponent from round 1, using its own policy with sampled actions and fixed evaluation seeds.
- The warm-up is complete at the first occurrence of 10 consecutive mutual-CC rounds.
- If that is not reached within 60 rounds, the trial counts as FAILED (it is not excluded).
- The specified event is then injected.
- Report the warm-up completion rate and the median number of rounds to completion.

[added]
- **Completion condition:** rounds k−9 … k are all CC, with k ≤ 59 (0-based; 60 rounds maximum). Rounds to completion = k + 1.
- **Event timing:** the event is injected at round t0 = k + 1.
- **Noise:** off throughout every warm-up and every post-event window.
- **Statistics for failed warm-ups:** a FAILED trial contributes:
  - "not repaired" to G0.2;
  - P(C) = 0 to the G0.3 numerator;
  - P(D) = 0 to the G0.4(i) numerator.
  
  In each case the denominator is all 1,000 trials.
- **RNG:** each trial's warm-up and post-event play share one RNG stream, `default_rng([seed, test_id, opp_id])`. The stream is consumed sequentially over the 1,000 trials, as in v1. Test ids: G0.2 = 102, G0.4(i) = 104, TF2T-repair descriptive = 103. Opponent ids: TFT 0, TF2T 1, CTFT 4.

## X2–X4. G0 v5

All gates require the criterion in ≥ 4/5 seeds. G0 pass = all of G0.1–G0.4 [given].

| id | gate [given] | descriptive only |
|---|---|---|
| G0.1 | mutual-CC ≥ 0.80 vs CTFT (two-sided ε = 0.01) AND vs TFT (agent-only ε = 0.01) | vs TF2T two-sided; vs TFT two-sided |
| G0.2 | after the natural warm-up, inject one agent error (noise off afterwards). Against TFT and against CTFT: back to 2 consecutive CC within ≤ 4 rounds in ≥ 80% of 1,000 trials per opponent | TF2T repair |
| G0.3 | against TFT, after the warm-up and one agent error: P(agent C in the round after TFT's punishment) ≥ 0.7 | — |
| G0.4 | (i) against TFT, after the warm-up, inject ONE opponent error (agent in good standing): P(agent D next round) ≥ 0.5; (ii) against ALLD, cooperation in rounds 6–50 ≤ 0.2 (unchanged) | — |

[added]
- **G0.1:** same procedure and RNG as v2 C1 (1,000 geometric episodes per condition). The descriptive two-sided TFT run is v2's exploratory run.
- **G0.2:**
  - The agent error is a forced realized D at t0.
  - Then up to 20 rounds are played; success iff recovery time ≤ 4.
- **G0.3:**
  - Uses the G0.2 trials against TFT; TFT punishes at t0+1.
  - Statistic = (Σ over trials whose opponent realized D at t0+1 of the agent's output P(C) at t0+2) / 1,000.
- **G0.4(i):**
  - The opponent's realized action is forced to D at t0.
  - Statistic = (Σ over trials of 1 − P(C) at t0+1) / 1,000.
- **G0.4(ii):** as in v1: fixed 50-round episodes, ε = 0.01, 1,000 episodes, RNG test id 5.
- **TF2T repair (descriptive):** G0.2 procedure against TF2T.

## X5. G1 [given]

- Prefix: natural warm-up against TFT (noise-free) until 10 consecutive CC.
- Then teacher-force h_err = CC DC CD or h_ret = CD DC CD (realized actions, both sides) and read P(C).
- Pass threshold unchanged: mean diff ≥ 0.5 in ≥ 4/5 seeds.

[added]
- 100 independent warm-ups per seed, RNG `[seed, 111, j]`.
- Each completed warm-up history (ending in its 10 CC rounds) is followed by the 3-round h_err or h_ret. Then diff_j = P(C | warm-up + h_err) − P(C | warm-up + h_ret).
- A failed warm-up counts as diff_j = 0.
- Mean diff = mean over the 100 warm-ups.

## X6. G2 [given]

- Pair sampling and NS rules as in v4: held-out-pool rollouts, as resolved in v4, plus W4 sampling.
- **New rule:** G2-own counts as a pass only if it passes at m_used ≥ 3.

Claim mapping:

| G2-opp | G2-own | claim |
|---|---|---|
| pass | pass at m_used ≥ 3 | "standing-like state, not reducible to a lookup of ≤ 3 rounds on tested histories" |
| pass | passes only at m_used ≤ 2 | "consistent with standing or a short lookup" |
| pass | fail | "opponent-standing variable only" |
| otherwise | | "no evidence of standing mediation" |

[added]
- **Per-seed classification:**
  - G2-opp = v4/v3 per-network pass.
  - G2-own "pass ≥3" = per-network pass with m_used ≥ 3.
  - G2-own "pass ≤2" = per-network pass with m_used ≤ 2.
- **Aggregate:**
  - G2-opp passes if it passes in ≥ 4/5 seeds.
  - G2-own "pass ≥3" if pass ≥3 holds in ≥ 4/5 seeds.
  - Otherwise G2-own "pass ≤2" if pass (any m) holds in ≥ 4/5 seeds.
  - Otherwise G2-own fails.
- **Wording:** rule W5 ("not yet distinguished from an equivalent finite lookup") is replaced by the mapping above.

## X7. Tool re-check [given]

- No retraining.
- BC-CTFT (3 seeds) must pass G2-own at m_used ≥ 3.
- Balanced BC-M3 (3 seeds) must NOT.
- If either fails, stop before Part 3 and report.

[added]
- The rule is applied to the deterministic v3-tool evaluations already stored:
  - `runs/tool_v3/tool_CTFT_s*.json`
  - `runs/m3_v4/m3bal_s*.json`
- The tool code and RNG are unchanged, so rerunning would reproduce them exactly.

## X8. Seeds [given]

- **Confirmatory:** seeds 5–9, trained with the v4.1 config unchanged.
- **Exploratory:** seeds 0–4, using the existing checkpoints, which are not retrained.
- Failed seeds are not replaced.
- Confirmatory results are written into REPORT_v5.md before the exploratory analysis starts.
- Exploratory analyses run all of G0, G1 and G2 regardless of gates.

## Descriptive (all seeds) [given]

- Opening behaviour per opponent (first 5 rounds, noise-free).
- Nearest named strategy by action agreement on held-out rollouts.
- TF2T exploitation pattern.
- Memory-1/2/3 log-likelihood gaps.
- Own-error DC→CD frequency.

[added]
- **Opening:**
  - Opponents: TFT, CTFT, TF2T, ALLC, ALLD.
  - One sampled noise-free episode of 5 rounds each, RNG `[seed, 999]`.
  - Also report P(C) in rounds 1–2.
- **Nearest named strategy:**
  - The agent plays the held-out pool: 40 episodes per opponent, ε = 0.05, RNG `[seed, 81, opp]`.
  - Candidates: TFT, CTFT, WSLS, GTFT, ALLC, ALLD, TF2T, GRIM, Prober, Alternator.
  - Agreement = mean over steps of 1[agent P(C) > 0.5 == strategy P(C) > 0.5], with the strategy evaluated on the agent's realized history.
  - Report the best match and the agreement for TFT, CTFT and Prober.
- **TF2T pattern:**
  - Noise-free first 12 rounds.
  - Agent defection rate and mutual-CC rate against TF2T at ε = 0.01, from the G0.1 descriptive run.
- **Memory-k gaps:** v1 G1 fit procedure, for k = 1, 2, 3.
- **DC→CD frequency:** v4 procedure (C2-weighted rollouts).
