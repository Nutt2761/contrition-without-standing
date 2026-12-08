# PROTOCOL v7: confirmatory test of R* and context gating (LOCKED)

This file was locked before seeds 10–14 were trained and before any new battery output was computed. Its hash is appended to `LOCK.txt`; earlier files are untouched.

Tag key:
- **[given]**: from the requester's v7 specification.
- **[added]**: details I fixed before locking.

## 1. R* definition [given + verified]

**Planner's formalisation:**
- DEFECT iff the last round = (agent C, opponent D) AND the agent's action two rounds back = C.
- Otherwise COOPERATE.

**R\*_v6 (the exact rule fitted in REPORT_v6):**
- Take h = (CC)×10 + S.
- If h[−1] = CD, cooperate iff own(h[−2]) = D.
- Otherwise cooperate.

**Verification:** the two definitions were compared on all 340 suffixes (L = 1..4) before this lock, using rule definitions only. **0 suffixes differ.** All six checks hold:
- CC CD → D
- CC DC CD → C
- CD DC CD → C
- DD CD → C
- CD DD → C
- DD CD DD → C

**Therefore one rule, R\*, is used.**

[added] If own(n−2) falls before round 0 (rollouts only), it is taken as C (same convention as v6).

## 2. Seeds [given]

- **Confirmatory:** seeds 10–14, trained with the v4.1 config exactly (PPO-GRU-64, γ = 0.9, lr = 3e-4, GAE 0.95, value normalisation, reward/5, C2 pool, 3e7 steps, final checkpoint).
- **Exploratory:** seeds 0–9, for all v7 hypotheses.
- No seed is retrained or replaced.

[added] The only code change is to widen the main-seed assertion in `search_v4.py` so it allows seeds 10–14.

## 3. H*_main (primary) [given]

**Battery:** identical to v6.
- Suffix lengths L = 1..4.
- Natural warm-up vs TFT until 10 consecutive CC; 100 warm-ups.
- Natural filter: ≥ 1 per 10^4 rounds, measured in the agent's own C2-pool rollouts at ε = 0.05.

**Supported if both of the following hold:**
- Agreement with R\* on the natural set is ≥ 0.90 in ≥ 4/5 seeds, AND
- On D_\*/CTFT ∩ natural (suffixes where R\* and R_CTFT disagree), agreement with R\* is ≥ 0.80 and agreement with R_CTFT is ≤ 0.20, in ≥ 4/5 seeds.

A seed is "not evaluable" if it has fewer than 5 such suffixes; that counts as not supporting.

All v6 candidates (CTFT, IS, TFT, GTFT, WSLS, ALLD) are reported for comparison.

[added] All v6 §A–§D definitions apply unchanged:
- RNG `[seed, 211, j]` and `[seed, 212]`.
- The agent's action is C iff mean P(C) ≥ 0.5.
- Agreement is unweighted.
- Log-likelihood uses ε_fit = 0.01.
- Rules are evaluated on (CC)×10 + S.
- For seeds 0–9, the existing v6 battery files are reused. They come from the identical, deterministic procedure.

## 4. H_ctx (secondary, context gating) [given]

The same battery is run after natural, noise-free warm-ups against each context opponent.

**Contexts:**
- **Reciprocator contexts:** CTFT, WSLS, GTFT. The warm-up ends at the first 10 consecutive CC. If that is not reached within 60 rounds, the warm-up is dropped and the drop rate is reported.
- **Hostile context:** ALLD. The agent plays 10 rounds naturally, with no CC requirement, then the suffix is applied.

**Locked predictions:**
- **(a)** R\* agreement on the natural set (using the TFT natural filter) is ≥ 0.85 after each reciprocator context, in ≥ 4/5 seeds.
- **(b)** After the ALLD context, mean P(C) over all 340 suffixes is lower than after the TFT context by ≥ 0.3, in ≥ 4/5 seeds.

[added]
- **Warm-ups:** 100 per context.
  - RNG `default_rng([seed, 221, ctx_id, j])`, with ctx_id CTFT = 1, WSLS = 2, GTFT = 3, ALLD = 4.
  - Agent actions are sampled.
  - GTFT's stochastic choices use the same stream.
- **(a) evaluation:**
  - R\* is evaluated on (CC)×10 + S. Every reciprocator warm-up ends in 10 CC, so this is exact.
  - A context counts for a seed only if it passes in that seed.
  - (a) needs all three reciprocator contexts to pass in ≥ 4/5 seeds.
  - A context with 0 completed warm-ups in a seed fails for that seed.
- **(b) evaluation:**
  - The TFT-context mean is the v7 primary battery's mean P(C) over all 340 suffixes.
  - The difference is TFT minus ALLD.
- **Also reported:** mean P(C) per context, agreement of every v6 candidate per context, and drop rates.

## 5. Ecology [given, analytic]

Uses the v6 code under the same conditions (ε = 0.05, δ = 0.99, uncapped). The per-opponent and C2-pool-weighted payoff of R\* is added to the v6 table, along with the lists of opponents where R\* differs from CTFT by ≥ 0.1.

[added] R\* as a finite-state machine:
- State: (own(n−1), own(n−2), opp(n−1)), initially all C.
- Action: D iff own(n−1) = C, opp(n−1) = D and own(n−2) = C.

## 6. Claim mapping [given]

- **If H*_main is supported:** "agents implement a context-gated one-shot-retaliation repair rule R* (when partner context is reciprocal), not standing".
- **If H*_main is not supported:** "repair rule not identified among locked candidates; CTFT is the closest description", plus the best candidate's numbers.
- **H_ctx (a) and (b)** are reported separately. If (b) is supported: "repair policy is gated by inferred opponent type".

## 7. Order [given]

1. Lock this file.
2. Train seeds 10–14 in the background. While they train, run all v7 analyses on seeds 0–9, labelled [exploratory]. Nothing in v7 changes because of those results.
3. Run H*_main, H_ctx and ecology on seeds 10–14.
4. Write the confirmatory results into REPORT_v7.md before writing the exploratory section.
5. Write the paper-ready table (v5–v7), with confirmatory and exploratory results separated.
6. No new candidate rules after the lock. Post-hoc fits may be reported only as "post-hoc, untested".
