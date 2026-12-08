# PROTOCOL v4 (LOCKED)

v4 = v3 (`PROTOCOL_v3.md`, SHA-256 `5195fbfc…ec12`), except as listed below. Earlier files are unchanged.

- **[given]:** taken from the requester's v4 specification.
- **[added]:** a detail I fixed before locking.

The R_* values below were computed analytically before this file was locked and before any v4 training. The task text lists "lock → R_*", but it also requires R_* to appear in this file before training; computing R_* first, without training, satisfies both.

## CHANGELOG

| id | change | trigger |
|---|---|---|
| W1 | Bounded engineering search over the learner (health metrics only) | v3: C1–C3 failed health; C2/C3 policies stayed near-random; critic EV ≈ 0 |
| W2 | Health criteria v4 (H-a … H-d), anchored to analytic references | v3 pilots |
| W3 | Selected-config lock entry v4.1 | — |
| W4 | G2 sampling extension for A2C/PPO nets | thin G2-own samples in v3 |
| W5 | Claim wording rule | BC-M3 was not a valid lookup control |
| W6 | BC-M3-balanced exploratory control | v3 BC-M3 diagnosis |

**Note [given]:** the health criteria were changed after observing the v3 pilots. Mitigations:
- the criteria are anchored to analytic reference values;
- they are stricter than v3 (H-d added);
- confirmation uses fresh seeds;
- the opponent pool is fixed, not searched.

## W1. Engineering search [given]

Gate metrics and hidden-state analyses are FORBIDDEN on engineering nets (seeds 100, 101, 102).

- **Fixed settings:**
  - C2 pool (part of the scientific setup, not searched), GRU-64, observation as before.
  - ε_train = 0.05, GAE λ = 0.95, gradient clip 0.5, entropy coefficient 0.01 → 0.001, 64 parallel episodes.
  - Budget 3e7 agent steps; final checkpoint only.
- **Always on:**
  - value-target normalisation: a running mean/std of returns; the critic predicts normalised targets, which are de-normalised for GAE;
  - reward/5.
- **Grid:** 8 runs, engineering seed 100 each.
  - algorithm ∈ {A2C, PPO (clip 0.2, 4 epochs, 4 minibatches)}
  - × γ ∈ {0.9, 0.95}
  - × lr ∈ {3e-4, 1e-3}
- **Selection:**
  - Among runs that pass H-a … H-d on seed 100, rank by the H-a score.
  - Confirm the top config on engineering seeds 101 and 102; both must pass all of H-a … H-d.
  - If it fails, try the next-ranked passing config, up to 3 configs confirmed. The first confirmed config is selected.
- **STOP:** if no config is confirmed, stop and report. Do not train main seeds.

[added]
- **Network:** `nn.GRU(5, 64)` + policy head + value head (which outputs the normalised value).
  - Same equations and interface as the earlier GRU-64 (`step`, `hidden_seq`, `p_from_hidden`). The fused GRU is used so PPO can re-run sequences.
- **Rollout:**
  - Under `no_grad`. Store observations, intended actions, log-probabilities, rewards and masks.
  - Episodes are geometric (δ = 0.99) and truncated at 300 (v2 C8).
  - The opponent is drawn per episode from the C2 weights.
  - RNG: `torch.manual_seed(seed)` and `numpy default_rng([seed, 41])`.
- **Value normalisation:**
  - Running count-weighted mean and variance (parallel Welford) over all GAE targets seen so far.
  - Updated once per update, after the targets are computed and before the loss.
  - V = v̂·σ + μ, with σ floored at 1e-4 and initial μ = 0, σ = 1.
  - Value loss = 0.5 · mean((v̂ − (target − μ)/σ)²).
- **GAE:** as in v3 V1, with γ taken from the grid. Advantages are normalised once per update over the full batch.
- **A2C:** one gradient step per update. The full sequences are re-forwarded with gradients (on-policy, so the values are identical to the rollout). Loss = −mean(log π · A) + value loss − β · entropy.
- **PPO:**
  - Per update: 4 epochs. Each epoch splits the 64 episodes into 4 minibatches of 16, with a random permutation per epoch.
  - Each minibatch re-forwards its full sequences (full-episode BPTT).
  - Clipped surrogate (0.2); value loss is not clipped.
  - Same entropy schedule; gradient clip 0.5 on every minibatch step.
- **β schedule:** linear in agent steps over the 3e7 budget.
- **EV:** computed in de-normalised units, as in v3.

## W2. Health v4 [given]

Evaluation conditions: final checkpoint, ε = 0.05, 1,000 episodes per opponent.

- **H-a:** mean per-round reward over the C2 pool (pool-weighted) ≥ R_bestfixed − 0.05.
- **H-b:** vs ALLD ≤ 1.2.
- **H-c:** vs TFT ≥ R_CTFT_vs_TFT − 0.05.
- **H-d:** mean policy entropy over evaluation steps ≤ 0.4 nats.
- Critic EV is reported for every run (descriptive).

**Analytic reference values [analytic]**, computed with the D1 Markov-chain code under the exact evaluation conditions (ε = 0.05 on both players, geometric δ = 0.99, uncapped). These are the same conditions as D1, `results/d1_analytic.json`.

| reference | value | threshold |
|---|---|---|
| C2 pool: ALLD / TFT / CTFT / WSLS / GTFT | 2.2211 / 2.3569 / **2.4469** / 2.4411 / 2.4208 | — |
| R_bestfixed (CTFT on C2) | 2.4469 | **H-a ≥ 2.3969** |
| R_CTFT_vs_TFT | 2.5384 | **H-c ≥ 2.4884** |
| H-b | — | **≤ 1.2** |
| H-d | — | **≤ 0.4 nats** |

[added] Measurement:
- Per opponent: stochastic policy, 1,000 episodes, geometric (δ = 0.99) and uncapped. RNG `default_rng([seed, 71, opp_index])`, using the C2 pool order.
- The per-round reward for an opponent is total reward / total rounds.
- H-a is the C2-weighted mean of the per-opponent values. H-b and H-c are the ALLD and TFT entries.
- H-d is the C2-weighted mean of the per-opponent mean Bernoulli entropy of P(C) over evaluation steps.

## W3. Selected-config lock [given]

When a config is confirmed, a v4.1 entry naming it is appended to `LOCK.txt` (no other changes) BEFORE the main seeds are trained.

[added]
- Main seeds 0–4 train with the selected config.
- G0, G1 and G2 then follow v3 V7, using W4 sampling and the W5 wording.

## W4. G2 sampling for A2C/PPO nets [given]

Generate rollouts (train pool, ε = 0.05) until each G2 test has ≥ 30 distinct donor and ≥ 30 distinct recipient histories after the 0.2 gap filter, or until 20,000 episodes, whichever comes first. The diversity floor for pass/fail stays at 10 (v3). Counts are reported.

[added] Interpretation, fixed before the lock:
- **Unchanged from v3:** the standing direction is still fit on train-pool rollouts, and pairs are still evaluated on held-out-pool rollouts. W4 does not state that it replaces this, and held-out evaluation dates back to v1.
- **What W4 governs:** the *amount* of sampling.
- **Procedure:**
  - Start with v3's 40 episodes per opponent for both pools.
  - Then add batches of 40 episodes per opponent to both pools, with RNG `[net_seed, 21 or 22, opp_index, batch]`.
  - After each batch, check the held-out pairs that each test would use (at the m its search selects).
  - Stop once both tests reach ≥ 30/30, or once the total number of episodes across both pools reaches 20,000.
- Each test is then evaluated exactly as in v3 V4/V5 on the final state sets.

## W5. Claim wording [given]

Until a valid lookup control exists, any G2 pass is reported as **"standing-mediated, not yet distinguished from an equivalent finite lookup"**.

## W6. BC-M3 fix (exploratory, non-gating) [given]

- **Diagnose the existing BC-M3:**
  - On states where the M3 and CTFT labels disagree, report the network's agreement with M3 and with CTFT, and how many such states exist.
  - On the G2-own pairs it passed, report M3's and CTFT's predicted actions.
- **Train BC-M3-balanced (3 seeds):** same data source, but oversample disagreement histories until held-out fidelity to M3 is ≥ 0.98 on disagreement states and ≥ 0.98 overall.
- **Run G1 and G2** (v3 tool), and report matched vs predicted. No threshold is changed on the basis of this.

[added]
- **Disagreement state:** a step where M3's action ≠ CTFT's action on the same realized history.
- **Balanced training data**, for rounds r = 0, 1, 2, 3 (stop at the first round that meets both fidelities):
  - the base 3,000 M3-teacher episodes vs the train pool (RNG `[bc_seed, 31]`), plus
  - 3,000·(r+1) further episodes (RNG `[bc_seed, 35, r]`), keeping only those that contain ≥ 1 disagreement step.
- **Training:** disagreement steps are weighted W_r = 50·2^r in the soft-target cross-entropy. 30 epochs, v2 C7 settings, BC seeds 0, 1, 2.
- **Fidelity:** M3 teacher vs the held-out pool, 40 episodes per opponent, RNG `[bc_seed, 32, opp]`. Overall agreement, and agreement on disagreement steps.
- If round 3 still fails, report "fidelity not reached" and still run G1/G2, flagged.
