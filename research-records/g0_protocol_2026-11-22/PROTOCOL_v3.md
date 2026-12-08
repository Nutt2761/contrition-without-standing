# PROTOCOL v3 (LOCKED)

v3 = v2.1 (`PROTOCOL_v2.1.md`, SHA-256 `947955bf…d040`, which amends `PROTOCOL_v2.md` `3e653508…c757`), except for the items below. Earlier files are unchanged. The lock entry is in `LOCK.txt`.

Tags:
- **[given]**: the requester's v3 specification.
- **[added]**: a detail I fixed before locking.

## CHANGELOG

| id | change | trigger |
|---|---|---|
| V1 | GAE(λ=0.95) with a bootstrapped critic replaces Monte Carlo returns | v2 pilots: value loss 300–360, collapse to near-ALLD (H2) |
| V2 | Three pre-declared candidate configs (C1–C3) plus a selection rule | v2 pilots failed health (H1) |
| V3 | Declared diagnostics D1 (analytic) and D2 (TFT-only A2C) | test H1 and H2; implementation check |
| V4 | New G2 pair selection: diversity rule plus per-recipient cap | v2 G2-own collapsed onto a single own-bad history |
| V5 | New G2 effect measure: model-relative normalised shift (NS) | v2's shift toward CTFT's predicted action conflated "has a standing variable" with "is exactly CTFT" |
| V6 | Tool validation re-run under V4–V5, plus an exploratory BC-M3 control | follows from V4–V5 |
| V7 | Full pipeline mapping and its stop rules | — |

## V1. Advantage estimator

**[given]** GAE(λ=0.95) with a bootstrapped critic. The rest of the C8 A2C spec is unchanged unless a config says otherwise.

**[added]**
- **TD error:** δ_t = r_t/5 + γ·V(s_{t+1})·(1 − d_t) − V(s_t), with γ = 0.99.
  - d_t = 1 at genuine termination (the geometric end).
  - At truncation (round 300), V(s_{t+1}) is the critic's value of the state after the last round, as in v2.
- **Advantage:** A_t = Σ_k (γλ)^k δ_{t+k} within the episode.
- **Value target:** A_t + V(s_t) (detached).
- **Policy loss:** uses A_t normalised per update, as in v2.
- **Explained variance (EV):** EV = 1 − Var(target − V) / Var(target) over the valid steps of an update. Reported as the mean over updates in the last 1e6 steps.

## V2. Candidate configs and selection

**[given]**
- **C1:** v2 train pool, uniform sampling, lr 3e-4, GAE.
- **C2:** reweighted train pool, lr 3e-4, GAE. Weights:
  - TFT, CTFT, WSLS, GTFT: 17.5% each (70% total);
  - ALLD 10%, ALLC 5%;
  - the 20 random memory-one strategies: 0.75% each (15% total).
- **C3:** C2 with lr 1e-3.

**Selection rule [given]:**
- Evaluate in the order C1 → C2 → C3. Select the FIRST config whose health criterion passes on 2/2 pilot seeds. Pilot seeds: C1 {90, 91}, C2 {92, 93}, C3 {94, 95}.
- Health criterion: on the final checkpoint, mean per-round reward vs TFT ≥ 2.5 AND vs ALLD ≤ 1.2.
- If no config passes: STOP, report, and do not train main seeds.
- Pilots report health metrics only: rewards per opponent, entropy, value loss, critic EV. No gate metrics and no hidden-state analysis.
- The selected config defines the training distribution. **All G0–G2 claims are conditional on it.**

**[added]**
- **Health measurement on the final checkpoint:**
  - 1,000 evaluation episodes each vs TFT and vs ALLD.
  - ε = 0.05 on both players, geometric δ = 0.99 (uncapped), stochastic policy.
  - RNG `default_rng([seed, 51, k])`, with k = 0 for TFT and 1 for ALLD.
  - Training-window rewards over the last 1e6 steps are also reported, but they do not gate.
- **Weighted sampling:** each episode's opponent is drawn from the categorical weights above.
- A failed config is not re-run with other seeds.

## V3. Diagnostics (exploratory; they cannot change any threshold)

**[given]**
- **D1 (analytic):**
  - For the v2 pool and the C2 pool: expected per-round reward (ε = 0.05, δ = 0.99) of ALLD, TFT, CTFT, WSLS and GTFT.
  - Also an oracle that knows the opponent's identity and plays the best response among {ALLD, ALLC, TFT, CTFT, WSLS} against each opponent.
  - Report the oracle − ALLD gap per pool.
- **D2:** A2C vs TFT only (seed 96, lr 3e-4, GAE). Report reward vs TFT and critic EV. If D2 fails to reach ≥ 2.5 vs TFT, flag a probable implementation bug and STOP before the pilots.

**[added]**
- **D1 computation:**
  - Exact product Markov chain over (agent state, opponent state), with independent flips of the realized actions at rate ε. Every strategy involved is a finite-state machine on realized actions.
  - Per-round reward = (1 − δ) Σ_t δ^t E[r_t], truncated at t = 5,000 (remainder < 1e-21).
  - Pool reward = the weighted mean over opponents.
- **D2:**
  - Budget 1e7 steps, C8/V1 spec, opponent always TFT.
  - Pass = final-checkpoint reward vs TFT ≥ 2.5, measured as in V2 (TFT only).

## V4. G2 pair selection (replaces v2's rule for both G2-opp and G2-own)

**[given]**
- **Diversity:** per test and per network, require ≥ 10 distinct recipient histories AND ≥ 10 distinct donor histories. "Distinct" means a distinct last-8 joint-action window.
- **Suffix length:** choose the largest matched-suffix length m that satisfies diversity. Start at the v2 value and decrease to m = 1. If diversity fails at m = 1, the test is "not evaluable".
- **Cap:** at most 20 pairs per recipient history.
- **Reporting:** statistics both pair-averaged and history-averaged; pass requires BOTH. Report the m used and the number of distinct histories per class.

**[added]**
- **Starting m:** 2 for G2-opp, 8 for G2-own (v2 m*).
- **Window key:** the tuple of the last min(8, t+1) rounds. Histories shorter than 8 rounds use their full length.
- **Candidate pairs:** same restriction and identical last-m rounds as in v2, with both orderings allowed.
  - Shuffle with `default_rng([net_seed, 24])`.
  - Apply the cap of 20 per recipient window key, then a total cap of 2,000 (kept from v2).
- **(a) and controls:** diversity is checked on the pairs that actually enter the NS computation, i.e. after the cap **and** after the 0.2 gap filter (V5).
- **(b):** uses the same m and the same cap, with no gap filter, and needs ≥ 10/10 distinct histories. Otherwise (b) is "not evaluable", which counts as a (b) failure.
- **History-averaged statistic:** the mean within each recipient window key, then the mean over keys.
- **Per-class counts:** distinct windows for each standing class (donor and recipient) are reported.

## V5. G2 effect measure (replaces v2's "shift toward the CTFT-predicted action")

**[given]**
- **Normalised shift:** NS = (P_int − P_rec) / (P_full − P_rec). P_full is P(C) after a full-state swap. It is read at t+1 for G2-opp, and at t+2 after teacher-forcing (agent C, opponent D) at t+1 for G2-own.
- **Gap filter:** only pairs with |P_full − P_rec| ≥ 0.2 are included.
- **(a) pass:** mean NS ≥ 0.7 for the standing-direction swap.
- **Controls:** norm-matched random direction (100 draws), mean |NS| ≤ 0.2; orthogonal-complement swap, mean NS ≤ 0.3.
- **(b) invariance:** same own and opponent standing, different raw history, same matched-suffix rule: |ΔP(C)| ≤ 0.1 (unchanged).
- **Secondary, non-gating:** the v2 CTFT-target shift is also reported.
- **"Shows no standing":** a network shows no standing if the test is not evaluable, or no pair meets the 0.2 gap, or NS < 0.3.

**[added]**
- **Swaps and direction:** the standing direction u, the projection swap, the orthogonal-complement swap and the random unit directions are defined as in v2 C4, using v2's RNG seeds.
- **Random-control statistic:** for each draw, compute the mean NS (pair-averaged and history-averaged). The statistic is the mean over the 100 draws of |that mean|. It must be ≤ 0.2 under both averages.
- **Orthogonal-complement statistic:** mean NS ≤ 0.3 under both averages. This is a one-sided bound.
- **(b) statistic:** ΔP = P_int − P_rec for the standing-direction swap. Criterion |mean ΔP| ≤ 0.1 under both averages.
- **"NS < 0.3"** in the no-standing verdict means the pair-averaged mean NS for the standing-direction swap.
- **Per-network pass for one test:** (a) and both controls and (b), each under both averages.

## V6. Tool validation (gates A2C analysis)

**[given]**
- BC-CTFT must pass G2-opp and G2-own in 3/3 seeds under V4–V5.
- BC-WSLS and BC-GTFT must show no standing in both tests.
- The v2 BC networks are reused, not retrained (their fidelity is already verified).
- **Exploratory control (report only, not gating):** BC-M3, a GRU-64 cloned from the deterministic memory-3 strategy with maximal action agreement to CTFT on train-distribution rollouts (ε = 0.05). Report its G1 diff and G2-opp/own (a) and (b). Planner's prediction: it passes G1 and (a), and fails (b) where its lookup differs from standing.

**[added]**
- The negative-control verdict must hold in 3/3 seeds for each of BC-WSLS and BC-GTFT.
- **BC-M3 extraction:**
  - Run CTFT against the v2 train pool (uniform), 1,000 episodes, ε = 0.05, geometric lengths, RNG `[0, 61]`.
  - Context = the last 3 realized joint actions, with start padding.
  - Action = CTFT's majority intended action in that context; ties and unseen contexts → C.
  - Clone a GRU with the v2 C7 settings, BC seed 0 only (exploratory).
  - Report its action agreement with CTFT on the same rollouts.

## V7. Full pipeline (only if V6 passes AND a config is selected)

**[given]**
1. Train main seeds 0–4 with the selected config, and use final checkpoints only.
2. Run G0 (v2 definition). Proceed to G1 only if G0 passes (≥ 4/5 seeds), and to G2 only if G1 passes.
3. G2 claims:
   - G2-opp and G2-own both pass (≥ 4/5 seeds) → "CTFT-like standing".
   - G2-opp only → "opponent-standing variable only".
   - Neither → "no evidence of standing mediation".
4. At each failed gate, stop and report which sub-criterion failed per seed, plus descriptive numbers (no further gates).
5. Also report, descriptively, the frequency per 1,000 rounds of the G1 probe history in the trained agents' own training rollouts.

**[added]**
- **G0 and G1 runs:** G0 uses `g0_evaluate_v2`, and G1 uses v2's probe and criteria, with each network's training seed as its evaluation seed. G2 per seed uses V4–V5 with net_seed = the training seed.
- **G2 pass per seed** = per-network pass for that test (V5).
- **Probe-history frequency:** each trained agent plays 1,000 episodes against opponents drawn from the selected config's weights, with ε = 0.05 and RNG `[seed, 12, 0]`, counted as in v1 §5.
- **"G2-own pass only"**, with G2-opp failing, maps to "no evidence of standing mediation", because the given mapping has no category for it. It is reported descriptively.
