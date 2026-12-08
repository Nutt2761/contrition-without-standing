# GATE 0 for v8: does standing pay beyond memory-2? (LOCKED, analytic only)

This file was locked before any computation. Its SHA-256 is appended to `LOCK.txt`, and earlier files are untouched. No neural network is trained.

- **[given]** marks the requester's definitions.
- **[added]** marks clarifications I fixed before locking.

## Game and value [given]

- Payoffs T = 5, R = 3, P = 1, S = 0.
- Execution noise ε = 0.05 on both players.
- Continuation δ = 0.99.
- V(π|o) = expected per-round payoff, starting from 10 rounds of mutual C.
- Computed with the exact Markov-chain code, extended so that the joint state includes both standings and the last 2 joint actions.

[added]
- **Formula:** V = (1−δ)·μ0ᵀ(I − δT)⁻¹ r. Here T is the transition matrix of the reachable product chain and r is the expected payoff per state.
  - This is an exact linear solve, which is the limit of the v6/v7 truncated sum.
  - The difference from truncating at t = 5,000 is below 1e-21.
- **Start state:** both players' state machines are fed 10 realized rounds of (C, C). The chain starts in the joint state that results.
  - For every C2 strategy this equals the fresh start used in v6/v7.
  - **Prober** is the exception. Fed 10 rounds of mutual C, it has "seen the opponent cooperate in rounds 2–3", so it defects forever. This follows its definition and is reported as such.
- **Reachable states:** the chain is built by BFS from the start state, over all four realized joint actions (noise makes all of them reachable).
- **Coop rate of o vs CTFT:** (1−δ)·μ0ᵀ(I − δT)⁻¹ c, where c is the probability that o's realized action is C in each state.

## Opponent space O [given]

**(i)** The 16 deterministic memory-one strategies.
- [added] Vector order: (CC, CD, DC, DD), from the opponent's own perspective.
- After the warm-up, the first move is the CC entry (v1 convention).

**(ii)** The 256 deterministic strategies q ∈ {0,1}^8 over Boerlijst et al.'s 8 (move, standing) joint states.
- [added] State definition, from the player's own perspective after each round. Each player's last move is tagged:
  - C if it cooperated;
  - Dg if it defected and is in good standing afterwards (a justified defection);
  - Db if it defected and is in bad standing.
  
  Standing follows the Boyd/Sugden rule used since v2 C6.
- [added] State order: (C,C), (C,Dg), (C,Db), (Dg,C), (Dg,Db), (Db,C), (Db,Dg), (Db,Db), as (own, opponent). (Dg, Dg) cannot occur.
- [added] Verification against `paper/posthoc/boerlijst_compare.py`: this order reproduces cTFT q = (1,1,0,1,0,1,1,1), Remorse q = (1,0,0,0,0,1,1,1) and Pavlov q = (1,0,0,0,1,0,1,1) = WSLS. That check is a definition check, not a computation result.
- q_k = 1 means cooperate in state k. The post-warm-up state is (C,C), with both players in good standing.

**(iii)** Named strategies: TFT, CTFT, WSLS, GTFT(1/3), TF2T, GRIM, Prober, ALLC, ALLD, Remorse, Prudent Pavlov.
- [added] Remorse and Prudent Pavlov exactly as in `paper/posthoc/boerlijst_compare.py`. Prudent Pavlov's state is (previous joint action, own defection tag ∈ {special, normal, none}).
- [added] The others as in v6/v7 (`scripts/ecology_v6.py`, `d1_analytic.py`).

[added] The C2 pool's opponents (including its 20 stochastic memory-one strategies) are also evaluated, because A(P8) needs them.

## Agent classes [given]

**M2 (standing-free):** all 2^16 deterministic memory-2 agent policies. The action is a function of the last 2 joint actions (own, opp), with the pre-history treated as CC.
- best_M2(o) = max over M2 of V(π|o).
- **Exhaustive** if feasible; otherwise hill-climbing.
- [added] **Exhaustive evaluation is used**: batched linear solves over all 65,536 policies for every opponent. The hill-climb cross-check is therefore not needed and not run.
- [added] Policy index: bit j (j = 0..15) is the action for the last-2 state with index 4·a(t−2) + a(t−1), where a ∈ {CC=0, CD=1, DC=2, DD=3} in (own, opp) order. Bit = 1 means C.

**S (standing):** {CTFT} ∪ {all 256 q-strategies from (ii), used as agent policies}. best_S(o) = max over S.

**Δ_o** = best_S(o) − best_M2(o).

## Standing-favouring opponent [given]

An opponent o is standing-favouring if all three hold:
- Δ_o ≥ 0.10, AND
- V(CTFT|o) ≥ 2.0, AND
- o is not ALLD-like: o's coop rate vs CTFT ≥ 0.5.

## Pool rule P8 [given]

- Keep C2's composition, but rescale all C2 weights by 0.6.
- Add the top-K standing-favouring opponents, sharing 40% weight equally, where:
  - K = min(4, number found), ranked by Δ_o;
  - at most 2 come from any single family (i)/(ii)/(iii).

[added]
- Ties in Δ_o are broken by family order (i) < (ii) < (iii), then by index.
- If an added opponent also appears in C2, its weights are summed.
- An opponent that is behaviourally identical to an already selected one is not skipped. The rule ranks by Δ only.

## Pool advantage and gate [given]

- A(P8) = Σ_o w_o · max(0, best_S(o) − best_M2(o)), over every opponent in P8.
- **GATE 0 PASSES iff** at least one standing-favouring opponent exists AND A(P8) ≥ 0.05 per round.
- **Regression check (must pass first):** under the conditions above, V(CTFT) and V(R\*) on C2, pool-weighted, must reproduce 2.4469 and 2.4428 within 1e-3.

## Reporting [given + added]

- **Top-15 by Δ_o:** description, Δ_o, the best_S strategy (q or CTFT), the best_M2 policy (16-bit string), V(CTFT|o) and V(R\*|o).
- **Top-3 trajectories** [added]:
  - Noise-free, starting after the warm-up. The agent's realized action in the first round is forced to D (one injected own error).
  - Then 8 rounds.
  - Shown for CTFT vs o and for best_M2 vs o.
- **G1-pattern frequencies** [added]:
  - Scripted CTFT plays P8 at ε = 0.05, for 20,000 episodes with geometric δ = 0.99 (uncapped). RNG `default_rng([8, 301])`.
  - Counts per 1,000 rounds of 3-round windows in CTFT's realized history equal to `CD DC CD` (h_ret-type) and `CC DC CD` (h_err).
- **Sensitivity (descriptive only; P8 stays locked):** A for K = 1, 2, 3, 4 and for 20%, 40% and 60% added weight (C2 rescaled to 1 − w).
- **If GATE 0 fails:** stop. The verdict is "standing does not pay beyond memory-2 against this opponent space".
- **If GATE 0 passes:** draft `PROTOCOL_v8_DRAFT.md`. It is not locked and nothing is trained.
