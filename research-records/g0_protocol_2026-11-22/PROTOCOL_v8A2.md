# PROTOCOL v8-A2: is the context gate a switch or graded? (LOCKED)

This file was locked before any v8-A2 computation. Its hash is appended to `LOCK.txt`, and earlier files are untouched. The structure follows an OSF preregistration.

- **[given]** marks requester text.
- **[added]** marks details I fixed before locking.

## 1. Hypotheses [given]

v8-A/v8-A.1 showed that context gating is causal in both directions. The context-end states form two tight clusters (within-context spread 0.00–0.23, between-context distance 5.6–6.7).

**Open question:** is the gate a SWITCH (bistable, attractor-like) or GRADED (a trust-like integrator)?

- **H_B1 (state):** under natural graded contexts, are the context-end states bimodal (SWITCH) or spread along d (GRADED)?
- **H_B2 (behaviour):** under causal interpolation of the context-end state, is P(C) a sharp or a gradual function of α?

## 2. Design

**A. Coordinate [given].** s(h) = ((h − m_TFT)·d) / ((m_ALLD − m_TFT)·d), so friendly = 0 and hostile = 1. The direction d and the means are frozen per seed.

[added] For agents:
- d, m_TFT and m_ALLD are recomputed with `v8a1.contexts(net, seed)` and `v8a.direction`. They use the same RNG `[seed, 401, ctx, j]` and the same fit split (j < 50), so they reproduce the v8A values exactly.
- m_TFT and m_ALLD are the fit-split means.

**B. Natural graded contexts, test 1 [given].**
- **Opponent TFT-q:** each round it plays TFT's move, but defects instead with probability q. q ∈ {0, 0.1, …, 1.0}.
- **Context:** 20 rounds, noise-free, using the agent's own sampled actions, with no CC requirement. 100 warm-ups per q per seed, with fixed evaluation seeds.
- **Recorded:** s at the end of the context, and mean P(C) over the v8A.1 primary suffix set (L = 4 ∩ natural), teacher-forced after the context.
- **Intermediate zone:** s ∈ [0.25, 0.75]. f_mid = fraction of warm-ups in the zone, pooled over q ∈ {0.2, …, 0.8}.
- **Label per seed:**
  - SWITCH if f_mid ≤ 0.10;
  - GRADED if f_mid ≥ 0.40 AND mean s is monotonic in q (Spearman ρ ≥ 0.9);
  - otherwise INTERMEDIATE.

[added]
- TFT's move is the agent's last realized move (C in round 1).
- RNG `default_rng([seed, 501, qi, j])`, qi = 0..10, j = 0..99. The same stream drives the agent's sampling and the opponent's q-defections.
- ρ is the Spearman correlation between q (11 values) and the mean s at each q.
- Mean P(C) for each q is averaged over the warm-ups and the primary suffixes.
- The natural set for agents comes from `runs/v6/battery_s{seed}.json`; for controls, from their own C2 rollouts (as in v8A.1).

**C. Causal interpolation, test 2 [given].**
- For α ∈ {0, 0.05, …, 1.0}, set the context-end state to h_α = (1−α)·m_TFT + α·m_ALLD, run the same suffix set, and record mean P(C).
- Fit a logistic in α.
- Transition width w = α(P at 90% of the range) − α(P at 10% of the range).
- **Label per seed:** SWITCH if w ≤ 0.2; GRADED if w ≥ 0.6; otherwise INTERMEDIATE.

[added] Fitting procedure:
- Model: P(α) = lo + (hi − lo)·σ(k(α − α0)).
- (α0, k) are found by grid search: α0 ∈ [−0.5, 1.5] in steps of 0.005, and |k| ∈ 10^[−1, 3] in 400 log steps, with both signs.
- For each (α0, k), lo and hi are solved by linear least squares. The best fit minimises the squared error.
- w = 2·ln 9 / |k|.
- If |P(α = 1) − P(α = 0)| < 0.2, the test is "not evaluable" for that seed. It is labelled NONE, which counts as no label.

**D. Overall label [given].** For each test, the overall label is the one shared by ≥ 4/5 confirmatory seeds; otherwise it is MIXED.

Claim mapping:

| H_B1 (state) | H_B2 (behaviour) | claim |
|---|---|---|
| SWITCH | SWITCH | "a bistable two-mode gate (attractor-like switch)" |
| GRADED | GRADED | "a graded trust-like variable gates repair" |
| GRADED | SWITCH | "graded internal evidence with a thresholded readout" |
| SWITCH | GRADED | report as unexpected |
| anything else | | "mixed / unresolved" |

**E. Descriptive (non-gating) [given].**
- s trajectories over the 20 context rounds for each q.
- Relaxation test: start from h_α, feed constant CC input for 30 steps (and, separately, constant DD), and record the final s against α.
- The q at which mean P(C) crosses 0.5.
- Histograms of s for each q.

[added]
- Trajectories report the mean s and the fraction of warm-ups with s ≤ 0.1 or s ≥ 0.9, at rounds 5, 10, 15 and 20.
- For the relaxation test, the input is the observation one-hot (CC or DD) on every step.
- The crossing point uses linear interpolation between grid points.
- Histograms use 10 bins over [−0.25, 1.25], with values clipped into the end bins.

## 3. Constructed controls: tool validation [given + added]

Each control is a recurrent model whose state includes the recent-rounds one-hot (for R\*) plus one latent. Its readout is R\*, gated off when the latent exceeds its threshold. Each control's d and means are defined from its own TFT and ALLD contexts, exactly as for agents.

| control | latent and rule | expected |
|---|---|---|
| **LATCH** (switch ground truth) | m ∈ {0, 1}: set m = 1 after 3 consecutive opponent defections; reset m = 0 after 3 consecutive mutual C | H_B1 SWITCH, H_B2 SWITCH |
| **COUNTER** (graded ground truth) | the running opponent defection rate (an exponential average with time constant 8 rounds); gate when it exceeds 0.5. For test 2 the readout uses the interpolated latent | H_B1 GRADED; H_B2 SWITCH (because the readout is thresholded) |

If either control fails to produce its expected labels: STOP. The tool is not validated.

[added] Construction [constructed]:
- **LATCH state:** the one-hot of the last **3** rounds (12 dimensions; it needs 3 rounds to detect "3 consecutive") plus m (1 dimension).
  - Update: shift in the new round. Then set m = 1 if all 3 slots show an opponent D, set m = 0 if all 3 slots show CC, and otherwise keep m. Interpolated m values are kept as they are.
  - Readout: D if m > 0.5; otherwise R\* on slots 1–2.
- **COUNTER state:** the one-hot of the last 2 rounds (8 dimensions) plus r.
  - Update: r ← r + (1[opponent D] − r)/8. The first-round flag leaves the state unchanged.
  - Readout: D if r > 0.5; otherwise R\* on slots 1–2.
- **Shared rules:**
  - Slot decoding is as for SHIFT-4 (argmax when the max entry is ≥ 0.5, otherwise the slot is empty; empty counts as C for R\*).
  - The start state is all zeros (latent 0).
  - The interface matches the GRUs.
- **Contexts:** the controls' TFT and ALLD contexts are built with the v8A procedure (`v8a1.contexts`).
- **Seeds:** the controls are deterministic, but TFT-q contexts are random, so each control is evaluated with RNG seeds 0, 1, 2. Tool validation requires the expected labels in 3/3 seeds for both controls.

**Anticipated risks** (recorded before the lock; no criterion was changed):
1. **The direction d mixes recent history with the latent.** For the controls, d includes the recent-rounds one-hot as well as the latent. So s at the end of a mixed-history context can fall in [0.25, 0.75] even when LATCH's latent is binary. That could make LATCH test as INTERMEDIATE or GRADED rather than SWITCH.
2. **COUNTER's gate threshold is spread over α.** For COUNTER, the mean P(C) at each α is averaged over suffixes with different numbers of opponent defections. Each suffix moves r differently, so the gate threshold in α varies by suffix, and the averaged curve may be gradual (w > 0.2). That would contradict the expected SWITCH label.

If either risk materialises, the locked STOP rule applies.

## 4. Sampling plan [given]

- **Confirmatory:** seeds 10–14.
- **Exploratory:** seeds 0–9, run only after the confirmatory results are written.
- No agent is trained.

## 5. Exclusions

None. Every warm-up counts, because the contexts have no completion requirement.

## 6. Deviations policy [given]

- Nothing changes after the lock.
- Bug fixes only for deviations from this text, logged in the report, with the affected parts rerun.
- After Part 2 (tool validation): report, then STOP. Agent seeds are analysed only after the user replies "run confirmatory".
