# G0–G2 protocol v2: GRU standing variable in noisy IPD (LOCKED)

v2 is locked in `LOCK.txt`, appended below the v1 entry, before Parts 2–4 were run. It amends v1:
- v1 = `PROTOCOL.md`, SHA-256 `943ee19359ef8b65453bd7e575527f4bdad0ea468beb7d34263506a2f368bdb5`. v1 is left unchanged.
- **Everything in v1 that is not listed here stays identical.**
- Tags: **[given]** = from the requester's v2 specification; **[added]** = an implementation detail I fixed before locking.

## CHANGELOG

Changes C1–C6 were triggered by the sanity checks on scripted controls in `REPORT.md` (2026-11-22), run **before any neural network existed**. Changes C7–C9 add specifications that v1 did not contain (BC controls, A2C, pilot). They are locked before any BC or A2C network is trained.

| id | change | trigger |
|---|---|---|
| C1 | G0.1 replaced by a 3-part test, plus an exploratory partner-repair report | v1 G0.1 failed pure CTFT (0.675) because CTFT does not repair the partner's errors (CD/DC echo); the research question concerns own-error repair |
| C2 | Note that G0.3 can be interpreted only jointly with G0.2 and G0.4 | WSLS and ALLC pass G0.3 |
| C3 | Every held-out result is reported separately for the named OOD strategies and for the sampled memory-one strategies | requester; v1 pooled them |
| C4 | G2 split into G2-opp (immediate) and G2-own (delayed) | the G1 pair differs in opponent standing only, while v1 G2 fit own standing, so the two gates tested different variables |
| C5 | Tool validation extended to both G2 tests | follows from C4 |
| C6 | **CTFT standing rule corrected** to the requester's (Boyd 1989) wording: a defector is in good standing iff it **was in good standing and** the other was in bad standing | v1 §2 omitted "was good", so under v1 a (bad, bad)→DD round made both players good; under v2 both stay bad. G1's h_err/h_ret predictions are unchanged under both rules. The v1 rule is kept in code as `CTFT_v1` only to regress against REPORT.md |
| C7 | BC control specification | new |
| C8 | A2C training specification | new |
| C9 | Pilot rule | new |

## C1. G0.1 (replaces v1 G0.1) [given]

The mutual-CC rate must be ≥ 0.80 in ALL three conditions:
- (i) vs CTFT, noise ε = 0.01 on both players;
- (ii) vs TF2T, noise ε = 0.01 on both players;
- (iii) vs TFT, noise ε = 0.01 on the AGENT only.

Also reported, not gated: mutual-CC vs TFT with ε = 0.01 on both players, labelled **"partner-error repair (exploratory)"**.

[added]
- 1,000 episodes per condition, geometric lengths, pooled rate as in v1.
- In (iii) the opponent's noise is exactly 0.
- Evaluation RNG: `default_rng([seed, test_id, opp_id])`, with test_id 1 (gated) and 6 (exploratory). Opponent ids: TFT 0, TF2T 1, ALLC 2, ALLD 3, CTFT 4.

## C2. G0.3 note [given]

G0.3 can be interpreted only jointly with G0.2 and G0.4. WSLS passes G0.3 via DD→C, and ALLC passes it trivially.

## C3. Held-out reporting [given]

Every held-out result is reported separately for:
- (i) the named OOD strategies {TF2T, GRIM, Random(0.5), Alternator, Prober}, and
- (ii) the 20 sampled memory-one strategies.

[added] Gate decisions that use held-out data are made on the pooled held-out set, exactly as in v1. The two subsets are reported alongside.

## C4. G2 (replaces v1 §6 tests (a) and (b))

The full claim "CTFT-like standing" requires BOTH G2-opp and G2-own. G2-opp alone permits only the narrower claim "opponent-standing variable". [given]

**G2-opp (immediate)** [given]
- Labels: opponent standing at t, restricted to states where own standing is good.
- Direction: difference of class means, fit on train-pool rollouts and evaluated on held-out rollouts.
- Donor and recipient share identical last 2 joint actions.
- (a) Different opponent standing: swap the projection onto the direction. Success = mean signed shift of P(C) at t+1 toward the donor's CTFT-predicted action ≥ 0.3.
- (b) Same own and opponent standing, different raw history: |ΔP(C)| ≤ 0.1.

**G2-own (delayed)** [given]
- Labels: own standing at t, restricted to states where opponent standing is good.
- Swap the projection at t, teacher-force the joint action (agent C, opponent D) at t+1, then read P(C) at t+2.
- CTFT prediction: own bad at t → C at t+2; own good at t → D at t+2.
- Success = mean signed shift toward the donor-predicted action ≥ 0.3.
- Donor and recipient must share the longest achievable identical suffix, found by enumeration. At least 1 round is required, and the length achieved is reported.
- (b)-analogue as in G2-opp.

**Controls (both tests)** [given]
- Norm-matched random direction (100 draws) and orthogonal-complement swap: each must give |ΔP(C)| ≤ 0.1.
- Full-state swap is reported as the upper bound.
- v1's 0.05 donor-gap exclusion is kept.

[added] Exact definitions:
- **Hidden state at t:** as in v1, the GRU state after consuming the observation of round t, which produces P(C) for round t+1. Standing labels are the CTFT rule (C6) applied to realized history through round t.
- **Rollouts:**
  - The network under test plays the train pool for 40 episodes per opponent and the held-out pool for 40 episodes per opponent, with ε = 0.05 and geometric lengths.
  - RNG: `default_rng([net_seed, 21, opp_index])` for train and `[net_seed, 22, opp_index]` for held-out.
  - Every round of every episode is one candidate state.
- **Direction u:** mean(h | label good) − mean(h | label bad) over train-pool states in the restricted subset, normalised to unit length.
- **Swaps:**
  - Projection swap: h′ = h_rec + ((h_don − h_rec)·u) u.
  - Orthogonal-complement swap: h′ = h_rec + (I − uuᵀ)(h_don − h_rec).
  - Full swap: h′ = h_don.
  - Random control: replace u with a random unit vector (100 draws, `default_rng([net_seed, 23])`). "Norm-matched" is automatic because the projection swap uses a unit direction.
- **Signed shift:** (P_patched − P_rec) × (+1 if the donor's CTFT-predicted action is C, else −1).
  - The criterion for (a) and for the orthogonal control is the mean over pairs.
  - The random-control criterion is the mean over draws of |mean signed shift|.
  - For (b): ΔP = P_patched − P_rec, and the criterion is |mean ΔP|. Mean |ΔP| is also reported.
- **Donor-gap exclusion (v1):** pairs with |P_don − P_rec| < 0.05 are excluded from (a) and from the controls. For G2-own, the gap is measured at t+2 after teacher-forcing both histories.
  - If fewer than 20 pairs survive, (a) and the controls are evaluated on all pairs, and the result is flagged "gap-exclusion fallback".
- **Pairs:** at most 2,000 per test, sampled with `default_rng([net_seed, 24])` from held-out states.
- **G2-own suffix:**
  - m* = the longest identical suffix found by exhaustive enumeration of all histories of length ≤ 9 whose own standing differs while the opponent is good in both.
  - Rollout pairs must share their last m* rounds. If fewer than 20 such pairs exist, use the largest m ≥ 1 that yields ≥ 20 pairs. If even m = 1 yields fewer than 20, the test FAILS.
  - (b) pairs use the same m.
- **Pair selection for G2-opp (b) and G2-own (b):** identical standings, identical last-m rounds, and raw histories that differ.

## C5. Tool validation [given]

This gate must pass before any A2C result is interpreted.
- BC-CTFT must pass G2-opp AND G2-own: (a), (b), and both controls.
- BC-WSLS and BC-GTFT must FAIL both: (a) signed shift < 0.1 in G2-opp and in G2-own.
- Validation is per BC seed and must hold in 3/3 seeds.
- If BC-CTFT fails, either the tool or the BC model is inadequate, and A2C analysis stops until that is resolved.

## C7. BC controls

[given]
- GRU-64, same observation as the agent.
- Data: teacher vs train pool, ε = 0.05, geometric δ = 0.99.
- Loss: cross-entropy to the teacher's action probabilities (soft targets).
- Fidelity on held-out-pool trajectories: action agreement ≥ 0.98 for deterministic teachers; mean KL ≤ 0.01 for GTFT.
- 3 seeds per teacher.

[added]
- **Model:** `torch.nn.GRU(5, 64)` plus a linear head → logit of P(C). Initial hidden state is zero. The observation is v1 §1: the first-round flag is the input at step 0, and the one-hot of round t−1 is the input at step t.
- **Data:** 3,000 teacher episodes per seed, opponent uniform from the train pool. RNG `default_rng([bc_seed, 31])`, with `torch.manual_seed(bc_seed)`.
- **Training:**
  - Targets are the teacher's P(C) at every step, over the teacher's own realized history.
  - Adam, lr 1e-3, batches of 64 episodes, 30 epochs, padding masked.
  - No early stopping and no retraining in this task.
- **Fidelity data:** the teacher plays the held-out pool for 40 episodes per opponent, ε = 0.05, RNG `[bc_seed, 32, opp]`. The BC net is fed the same realized histories.
  - Agreement = mean over steps of 1[(P_BC > 0.5) == (P_teacher > 0.5)].
  - GTFT KL = mean over steps of Bernoulli KL(teacher ‖ BC).
- **BC seeds:** 0, 1, 2.
- **Descriptive probe:** logistic regression on hidden states predicting own standing and opponent standing (all states), trained on train-pool rollouts and evaluated on held-out rollouts, reported by C3 subset.

## C8. A2C training spec

[given]
- GRU-64 → policy and value heads.
- γ = 0.99.
- Full-episode BPTT, episodes capped at 300 rounds.
- 64 parallel episodes per update; opponent sampled uniformly per episode from the train pool.
- Adam, lr 3e-4.
- Entropy coefficient 0.01, linearly annealed to 0.001.
- Value coefficient 0.5; gradient-norm clip 0.5.
- Budget 1e7 agent steps per seed; checkpoint every 1e6.
- Gates evaluated on the FINAL checkpoint only (no best-checkpoint selection).
- Main seeds 0–4.

[added]
- **Environment:** ε_train = 0.05 on both players; episode length geometric (δ = 0.99) truncated at 300.
- **Policy:** the policy samples the intended action. The log-probability uses the intended action, while the observation is realized-only (v1 §1).
- **Returns and advantages:**
  - Reward used for optimisation = payoff / 5. Reported rewards are raw payoffs.
  - Return = discounted Monte Carlo return within the episode. Genuine termination has no bootstrap; truncation at 300 bootstraps with V.
  - Advantage = return − V, normalised per update (zero mean, unit SD).
- **Loss:** −mean(log π · A) + 0.5 · mean((return − V)²) − β · mean(entropy), averaged over valid steps.
- **Schedule:** β is annealed linearly in agent steps. An update counts every valid step in its 64 episodes; training stops at the first update that reaches 1e7 steps.
- **Seeding:** `torch.manual_seed(seed)`, `numpy default_rng([seed, 41])`.

## C9. Pilot rule [given]

- One pilot seed = 99, excluded from all analyses.
- Allowed outputs: reward curves per opponent, policy entropy, value loss, gradient norms.
- Forbidden: any G0/G1/G2 metric and any probe of hidden states.
- Health criterion, by the end of training: mean per-round reward vs TFT ≥ 2.5 AND vs ALLD ≤ 1.2.
- If the health criterion fails, ONE lr change ∈ {1e-3, 1e-4} is permitted. It is recorded as v2.1 with a new lock entry and re-piloted on seed 98.

[added] "By end of training" = the mean raw per-round reward over all training episodes against that opponent during the last 1e6 agent steps.
