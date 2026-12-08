# PROTOCOL v6: repair-rule characterisation battery (LOCKED)

This protocol is descriptive and characterisation-only. It does not train anything and does not change any v5 conclusion.

- **Checkpoints:** the existing v4.1 final checkpoints. Seeds 5–9 are primary; seeds 0–4 are [exploratory].
- **Lock order:** this file was locked before any battery output was computed. The hash is appended to `LOCK.txt`, and earlier files are untouched.
- **Notation:** [given] = from the requester's v6 specification; [added] = a clarification I fixed before locking.

## A. Battery [given]

- **Warm-ups:** for each seed, 100 natural warm-ups against TFT, noise-free. Each ends at the first run of 10 consecutive mutual-CC rounds (v5 definition: at most 60 rounds; agent actions are sampled).
- **Suffixes:** after each warm-up, teacher-force a suffix S of realized joint actions (agent, opponent). Every S of length L = 1..4 is tested: 4 + 16 + 64 + 256 = 340 suffixes.
- **Recorded per suffix:** mean P(C) at the next step over the 100 warm-ups, and its SD.
- **Natural frequency:** each suffix's frequency in the agent's own rollouts against the C2 pool at ε = 0.05, per 10^5 rounds, from ≥ 20,000 episodes per seed. It is measured on the exact last-L window, after any prior history.

[added] Procedure details:
- **Warm-up RNG:** `default_rng([seed, 211, j])`, j = 0..99.
- **Failed warm-ups:** if a warm-up does not complete, it is dropped from that seed's battery, and the number of completed warm-ups is reported. In v5 every warm-up against TFT completed.
- **Computing P(C):**
  - The GRU state after the complete warm-up history is computed first (the state that would produce P(C) for the next round).
  - The suffix observations are then fed from that state, and P(C) is read after the last suffix round.
  - P(C) is the agent's output probability; no actions are sampled during the suffix.
- **Rollouts for natural frequency:**
  - The agent plays 20,000 episodes against opponents drawn from the C2 weights, with ε = 0.05 on both players.
  - Episode length is geometric with δ = 0.99, uncapped. RNG `default_rng([seed, 212])`.
- **Window counting:** for each L, count every window h[t−L : t] with L ≤ t ≤ len(h) − 1, i.e. every window that is followed by an agent decision.
  - Frequency = count / (total rounds) × 10^5.
  - Windows that start at round 0 are included.
- **Agent action:** C iff mean P(C) ≥ 0.5.

## B. Candidate rules [given, written out]

Notation:
- h = full realized history, (own, opp) per round. The decision is for round n = len(h).
- Every rule starts from the warm-up state "all CC".
- [added] Rules are evaluated on the canonical history (CC)×10 + S. Every real warm-up ends in ≥ 10 CC rounds and L ≤ 4, so each rule's prediction depends only on S.

| rule | definition (C = cooperate) |
|---|---|
| R_CTFT | Boyd/Sugden standing, the rule used since v2. Both players start good. A cooperator becomes good. A defector is good iff it was good and the other was bad before that round; otherwise it is bad. Defect iff own good AND opponent bad. |
| R_IS | If opp(n−1) = C: C. If opp(n−1) = D: C iff own(n−2) = D, otherwise D. |
| R_TFT | C iff opp(n−1) = C. |
| R_WSLS | C iff own(n−1) = opp(n−1). |
| R_GTFT | P(C) = 1 if opp(n−1) = C, else 1/3. Its action is C iff P(C) ≥ 0.5, so after an opponent D its action is D. |
| R_ALLD | D. |

[added] Edge cases:
- **R_IS when n−2 < 0:** this happens only in the natural-frequency rollouts' first rounds, never in the battery. In that case own(n−2) is taken as C (the warm-up state "all CC").
- **R_IS when L = 1:** own(n−2) is the last warm-up round, which is C.

## C. Subsets [given]

- **D_IS/CTFT:** the suffixes where R_IS and R_CTFT predict different actions. This set is computed from the rules alone, before any agent output exists.
- **Natural filter:** the primary analysis uses suffixes with natural frequency ≥ 1 per 10^4 rounds (≥ 10 per 10^5) in that seed. The secondary analysis uses all 340.

## D. Locked hypotheses [given]

Seeds 5–9 are primary; seeds 0–4 are exploratory.

- **H_IS is supported** if, on D_IS/CTFT ∩ natural filter, the agent's agreement with R_IS is ≥ 0.80 AND its agreement with R_CTFT is ≤ 0.20, in ≥ 4/5 seeds.
  - If D_IS/CTFT ∩ natural filter has fewer than 5 suffixes in a seed, that seed is "not evaluable" and counts as not supporting.
- **Reported for every candidate:**
  - agreement on (i) the natural-filtered set, (ii) all 340, (iii) D_IS/CTFT;
  - mean log-likelihood using the agent's P(C) as data. GTFT is treated as probabilistic; deterministic rules are smoothed with ε_fit = 0.01.
- **Ranking:** rules are ranked by (i). If H_IS fails, state the best candidate and its agreement. If no candidate reaches 0.80 on (i), say "rule unidentified among candidates".

[added]
- **Agreement:** the unweighted fraction of suffixes in the set where the rule's action equals the agent's action.
- **Set (iii) for the H_IS test:** D_IS/CTFT ∩ natural filter. The unfiltered D_IS/CTFT is also reported.
- **Log-likelihood:**
  - Mean over the 340 suffixes of p·log q + (1−p)·log(1−q).
  - p = the agent's mean P(C).
  - q = (1−ε_fit)·r + ε_fit·(1−r), where r is the rule's P(C) (0/1 for deterministic rules, and 1 or 1/3 for GTFT).
  - It is also reported on the natural-filtered set.
- **Seed-averaged candidate table:** mean, plus the min–max over seeds.
- **Top-10 disagreements (§4 of the report):**
  - Best candidate = the rule with the highest seed-averaged (i) over seeds 5–9.
  - Candidate suffixes = those that pass the natural filter in ≥ 1 primary seed and where the seed-averaged agent action differs from that rule.
  - Ranked by mean natural frequency over seeds 5–9.

## E. Memory sufficiency (descriptive) [given]

For all suffix pairs of length 3–4 that share the last 2 joint actions, report the distribution of |ΔP(C)| and the fraction > 0.2, for natural-filtered pairs and for all pairs.

[added]
- Pairs are formed within the same length L.
- A pair is natural-filtered if both suffixes pass the filter.
- Distribution summary: median, 90th percentile and max, per seed; then the seed range.

## F. Ecology [given, analytic]

Conditions: the D1 Markov-chain code under the v4 health-evaluation conditions (ε = 0.05 on both players, δ = 0.99, uncapped).

- Expected per-round payoff of R_IS and R_CTFT, and of TFT, WSLS and GTFT, against each C2-pool opponent and pool-weighted.
- Also enumerate all 16 deterministic memory-one opponents plus the named strategies {TFT, CTFT, WSLS, GTFT, TF2T, GRIM, ALLC, ALLD, Prober}.
- List every opponent where R_CTFT beats R_IS by ≥ 0.1 per round, and vice versa.

[added] Finite-state forms:
- **R_IS:** state (own(n−1), own(n−2), opp(n−1)), initially all C.
- **TF2T:** state = the opponent's last two actions.
- **GRIM:** a triggered flag.
- **Prober:** state (round index capped at 3, whether the opponent cooperated in rounds 2–3 so far, the opponent's last action).
- **Deterministic memory-one vectors:** order (CC, CD, DC, DD); the first move uses p_CC (convention from v1).
