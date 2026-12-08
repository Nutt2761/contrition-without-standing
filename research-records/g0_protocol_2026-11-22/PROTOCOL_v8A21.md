# PROTOCOL v8-A2.1: switch vs graded, redesigned tool (LOCKED)

- **Base:** PROTOCOL_v8A2 (`d7c91e92…e3e7`), with the changes listed below. The v8A2 files are untouched, and the SHA-256 of this file is appended to `LOCK.txt`.
- **Last attempt:** this is the final attempt on this line. If validation fails, v8-A2 is closed.
- **Tags:** [given] = requester text; [added] = a detail I fixed before locking.

## CHANGELOG

These changes were triggered **only by the constructed-control results** in REPORT_v8A2_tool.md. **No agent state has been analysed** under v8-A2.

| id | change | trigger |
|---|---|---|
| B1 | Test 1 uses open-loop contexts, with the last 2 rounds teacher-forced to CC | Closed-loop feedback made COUNTER's graded latent bimodal (a new finding), and s mixed in recent history |
| B2 | Test 2 uses a per-suffix transition width (the median over suffixes) | Suffix averaging smoothed a per-suffix hard threshold |
| B3 | New descriptive: s with the recent-history directions projected out | s mixed in recent history |
| B4 | Controls: LATCH (rebuilt, see [added]), COUNTER, and COUNTER-SOFT (new). All three must give their expected labels in 3/3 seeds, otherwise v8-A2 is closed | — |

## B1. Open-loop contexts, test 1 [given]

- **Context, 20 rounds:**
  - Rounds 1–18: the opponent's actions follow a pre-generated sequence with exactly round(r·18) defections at uniformly random positions. The opponent does not react to the agent. The agent samples its own actions.
  - Rounds 19–20: teacher-forced to CC for **both** players, so the last two joint actions are identical across r.
- **Grid:** r ∈ {0, 0.1, …, 1.0}; 100 sequences per r per seed, with fixed evaluation seeds. The same sequences are used for every model.
- **Coordinate s:** measured at the end of the 20 rounds.
  - Agents: the frozen v8A direction d and means.
  - Controls: their own d and means, from the r = 0 and r = 1 contexts of this design.
- **H_B1 (form unchanged):** f_mid = fraction of contexts with s ∈ [0.25, 0.75], pooled over r ∈ {0.2, …, 0.8}.
  - SWITCH if f_mid ≤ 0.10.
  - GRADED if f_mid ≥ 0.40 AND Spearman ρ(r, mean s) ≥ 0.9.
  - Otherwise INTERMEDIATE.

[added]
- **Opponent sequences:** RNG `default_rng([601, ri, j])`. The RNG does not depend on the model or the seed, so the sequences are identical for every model and every evaluation seed.
- **Agent sampling:** RNG `default_rng([seed, 602, ri, j])`.
- **Forced rounds:** rounds 19–20 are realized (C, C) for both players, i.e. the agent observes CC.
- **Agents' frozen d and means:** recomputed with `v8a1.contexts(net, seed)` (same RNG, fit split j < 50) and `v8a.direction`.
- **Controls' d and means:** d = normalise(mean h_end[r = 1, j < 50] − mean h_end[r = 0, j < 50]); m_T and m_A are those two means.
- **f_mid** uses all 100 contexts at each r.
- **Also reported:** mean P(C) per r over the primary suffixes, teacher-forced after the context (descriptive), and the r at which it crosses 0.5.

## B2. Per-suffix transition width, test 2 [given]

- For each suffix (L = 4 ∩ natural) with |P(α = 0) − P(α = 1)| ≥ 0.2: fit the logistic in α and compute w.
- **Summary:** the median w over those suffixes. The IQR and the number of suffixes are also reported.
- **Labels:** SWITCH if median w ≤ 0.2; GRADED if median w ≥ 0.6; otherwise INTERMEDIATE.

[added]
- **Interpolated state:** h_α = (1−α)·m_T + α·m_A, with the same means as in test 1 (the frozen v8A means for agents; the B1 means for controls).
- **α grid:** 0, 0.05, …, 1.
- **Logistic fit:** v8A2's grid-search procedure, w = 2 ln 9 / |k|.
- **Fewer than 5 qualifying suffixes:** the test is "not evaluable" (labelled NONE).

## B3. Descriptive: s with recent history projected out [given]

The recent-history subspace is estimated by regressing h on the recent joint-action one-hots at the end of the r = 0.5 contexts. That subspace is projected out, and s is recomputed.

[added] **Clarification:** under B1 the last two rounds are always forced to CC, so they never vary and cannot be regressed on.
- **Regressors:** the 16-way one-hot of the joint actions in the last two **free** rounds (rounds 17–18), from the r = 0.5 contexts.
- **Subspace B:** the span of the 16 fitted coefficient vectors, after centring.
- **Recomputed coordinate:** P⊥ = I − proj_B and d⊥ = normalise(P⊥d). Then s⊥(h) = (P⊥(h − m_T))·d⊥ / (P⊥(m_A − m_T))·d⊥.
- **Reported:** f_mid⊥ and ρ⊥ under the same rules as test 1. These are descriptive only.

## B4. Controls (constructed, no training) [given]

| control | latent | readout | expected H_B1 | expected H_B2 |
|---|---|---|---|---|
| LATCH | switch | hard | SWITCH | SWITCH |
| COUNTER | graded | hard threshold | GRADED | SWITCH |
| COUNTER-SOFT (new) | graded | graded: P(C) = R\*'s action probability × (1 − latent), latent as in COUNTER | GRADED | GRADED |

All three controls must give their expected labels in 3/3 seeds. Otherwise: STOP and close v8-A2, report "switch vs graded not resolvable with this tool", and make no further redesign.

[added] Construction:
- **LATCH (rebuilt for B1):**
  - State: the last-2 one-hot (8) + m (1) + opponent-D run length u (1) + mutual-CC run length v (1). u and v are each capped at 3 and stored as /3.
  - Update for a round (own, opp):
    - u ← min(u + 1/3, 1) if the opponent played D, else 0.
    - v ← min(v + 1/3, 1) if the round was CC, else 0.
    - m ← 1 if u ≥ 1 − 1e-6; m ← 0 if v ≥ 1 − 1e-6; otherwise m stays the same.
  - Readout: D if m > 0.5, otherwise R\* (on the last-2 slots).
  - This keeps the rule "set after 3 opponent defections, reset after 3 mutual C". It replaces the last-3 one-hot used in v8A2, so that after the forced CC rounds the state varies only through m and v.
- **COUNTER:** as in v8A2. The last-2 one-hot plus r, updated as r ← r + (1[opponent D] − r)/8. Readout: D if r > 0.5, otherwise R\*.
- **COUNTER-SOFT:** the same state as COUNTER. P(C) = R\*(last-2 slots) × (1 − clip(r, 0, 1)).
- **Seeds:** the controls are evaluated with seeds 0, 1, 2. Natural sets come from their own C2 rollouts, as in v8A.1.

**Anticipated risk** (no criterion changed): COUNTER's EMA (τ = 8) weights recent free rounds heavily. With defection positions drawn at random, s varies within each r, and contexts with r = 0.2 or 0.8 may fall outside the zone. That could keep f_mid below 0.40, in which case the closure rule applies.

## 5. Claim mapping and seed roles [given]

Both are unchanged from v8A2:
- Confirmatory seeds 10–14 come first and are written up before the exploratory seeds 0–9 are run.
- Agents are analysed only after the user replies "run confirmatory".
