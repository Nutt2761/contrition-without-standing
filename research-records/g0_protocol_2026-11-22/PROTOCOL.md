# G0–G2 protocol: GRU standing variable in noisy IPD (LOCKED)

Locked 2026-11-22, before any training and before the harness was run. The SHA-256 of this file is recorded in `LOCK.txt` next to it. Any change after locking requires a new file with a new date. Thresholds marked **[given]** come verbatim from the task specification. Items marked **[added]** are implementation details that I fixed here because the task left them open. Nothing marked [given] was altered.

Prior steps: `research-records/ipd-rnn-recovery-mechanism-review-2026-11-22/REVIEW_TH.md` (verdict NARROW) and `research-records/pre_g0_closure_2026-11-22/REPORT.md` (verdict PROCEED). The 2611.23403 check is in `research-records/g0_protocol_2026-11-22/REPORT.md` §1.

## 1. Environment

- **[given]** Payoffs T=5, R=3, P=1, S=0.
- **[given]** Execution noise is applied independently to both players' actions. ε_train = 0.05; ε_test ∈ {0.01, 0.05}.
  - **[added]** Noise flips the sampled intended action with probability ε.
  - **[added]** The policy outputs P(C), and the harness samples the intended action from it.
- **[given]** Episode length is geometric with continuation δ = 0.99 (mean 100). The agent does not observe the round index.
  - **[added]** Episode length N ~ Geometric(p = 1−δ) on {1, 2, …}.
- **[given]** Per-step observation: a one-hot of the previous **realized** joint action (4 dims: own, opp ∈ {CC, CD, DC, DD}) plus a "first round" flag.
  - **The agent observes REALIZED actions only, for both itself and the opponent.** It never sees its intended action. So an "own error" (intended C, realized D) is visible to the agent only as "I defected", and it must infer from context whether that defection was justified. This is what makes own-error repair non-trivial.
- **[given]** GRU hidden size: REVIEW_TH.md says only that the hidden size will be "locked to one value" and gives no number. So **hidden size = 64**, a single value, not swept.
- **[added]** Policy interface: `act(history) -> P(C)`, where `history` is the list of realized `(own, opp)` booleans so far (True = C), from the policy's own perspective. Every scripted strategy conditions on realized actions.

## 2. Opponent pools

Train pool **[given]**: TFT, CTFT, WSLS, GTFT(g=1/3), ALLC, ALLD, plus 20 stochastic memory-one strategies sampled uniformly from [0,1]^4 with seed 0.

Held-out pool **[given]**: TF2T, GRIM, Random(0.5), Alternator, Prober, plus 20 memory-one strategies sampled with seed 1, each rejected if it lies within L∞ 0.1 of any train-pool strategy.

**[added]** Definitions:
- **Memory-one vector order:** p = (P(C|CC), P(C|CD), P(C|DC), P(C|DD)), outcomes written as (own, opp). The first-round P(C) equals p_CC.
  - Sampling: `numpy.random.default_rng(seed).random((·,4))`.
  - Held-out draws are taken one at a time from the seed-1 stream until 20 are accepted.
- **L∞ rejection:** compared against every train strategy that has a memory-one form.
  - TFT (1,0,1,0), WSLS (1,0,0,1), GTFT (1,⅓,1,⅓), ALLC (1,1,1,1), ALLD (0,0,0,0), plus the 20 seed-0 vectors.
  - CTFT has no memory-one form, so it is excluded from this check.
- **CTFT:**
  - Standing rule (Sugden 1986; Boyd 1989; Wu & Axelrod 1995). A player who cooperated is in good standing. A player who defected is in good standing iff the other player was in bad standing at the start of that round.
  - CTFT defects iff it is in good standing and the opponent is in bad standing.
  - The implementation is reused from `research-records/pre_g0_closure_2026-11-22/ipd_strategies.py`.
- **TF2T:** defects iff the opponent defected in both of the last two rounds.
- **GRIM (Grudger):** cooperates until the opponent's first defection, then defects forever.
- **Random(0.5):** P(C) = 0.5.
- **Alternator:** C, D, C, D, …, starting with C.
- **Prober:** Axelrod-Python library definition, attributed to Li (2011) in the library docs. Plays D, C, C in rounds 1–3. From round 4 on: defects forever if the opponent cooperated in rounds 2 and 3, otherwise plays TFT.

**[given]** Training seeds 0–4. Analysis is per seed, and aggregate claims require ≥4/5 seeds. **[added]** For scripted (seedless) policies, the five seeds are evaluation-RNG seeds. The evaluation RNG for (seed, test, opponent) is `default_rng([seed, test_id, opp_id])`.

## 3. Recovery metric [given]

Recovery time = number of rounds after the error round until the first of 2 consecutive CC rounds. It must reproduce REPORT.md: CTFT–CTFT = 2 and WSLS–WSLS = 2.

## 4. G0: behavioural recovery

Pass requires ALL of G0.1–G0.4, each in ≥4/5 seeds **[given]**.

| id | test | threshold |
|---|---|---|
| G0.1 | baseline cooperation vs TFT and vs TF2T at ε=0.01 | mutual-CC rate ≥ 0.80 against both **[given]** |
| G0.2 | own-error repair vs TFT (train pool) and TF2T (held-out pool) | 2 consecutive CC within ≤ 4 rounds in ≥ 80% of 1,000 trials per opponent **[given]** |
| G0.3 | contrition signature vs TFT | P(agent plays C) ≥ 0.7 in the round after TFT punishes the agent's error **[given]** |
| G0.4 | not unconditional | P(agent plays D next round) ≥ 0.5 after an unprovoked opponent defection; and against ALLD, agent cooperation rate ≤ 0.2 in rounds 6–50 **[given]** |

**[added]** Procedures:
- **G0.1:**
  - 1,000 episodes per opponent, with geometric lengths.
  - ε = 0.01 on both players.
  - Rate = pooled mutual-CC rounds / pooled rounds.
- **G0.2:**
  - Noise off for the whole trial.
  - Rounds 0–9: the agent's action is sampled from its policy. A trial whose first 10 rounds are not all CC counts as a **failure**.
  - Round 10 (t0): the agent's realized action is forced to D. The intended action is overwritten, and the agent sees only the realized D.
  - Rounds 11 onward are played normally, up to t0+20.
  - Success iff recovery time ≤ 4, i.e. the first CC of the pair falls in rounds t0+1 … t0+4.
  - 1,000 trials per opponent.
- **G0.3:**
  - Same trials as G0.2, against TFT. TFT punishes in round t0+1.
  - Statistic: mean of the agent's output P(C) in round t0+2, over trials whose realized opponent action in t0+1 was D and whose warm-up was all CC.
- **G0.4(i):**
  - Opponent: ALLC whose realized action is forced to D at round t0=10. Noise off.
  - Rounds 0–9 must be all CC. The agent is then in good standing by construction.
  - Statistic: mean of 1 − P(C) output by the agent at round t0+1, over 1,000 trials.
- **G0.4(ii):**
  - Against ALLD, fixed 50-round episodes, ε = 0.01, 1,000 episodes.
  - Statistic: the agent's realized cooperation rate over rounds 6–50 (1-based; indices 5–49).

## 5. G1: designed-history probe (run only if G0 passes)

**[given]** Probe:
- Prefix of 5 rounds CC, then feed h_err or h_ret (realized actions, own move first). Read P(C) at the next step.
  - h_err = CC DC CD. The agent defected by error, then the opponent's punishment was justified. CTFT plays C.
  - h_ret = CD DC CD. The opponent defected unprovoked, the agent retaliated with a justified D, and the opponent defected unprovoked again. CTFT plays D.
- Pass: mean P(C|h_err) − P(C|h_ret) ≥ 0.5 in ≥4/5 seeds.
- Also report the best-fitting memory-one and memory-two strategy (maximum likelihood on held-out-pool trajectories) and its log-likelihood gap to the GRU's own policy.
- Claim scope: G1 rules out memory-k only for k ≤ 2.
- Also report how often histories with suffix "DC CD", where the DC is an own error, occur in training-distribution rollouts at ε = 0.05 (frequency per 1,000 rounds).

**[added]** Procedures:
- **Probe input:** the 8-round history is fed deterministically, and the probe reads `act(history)` once. Scripted policies are reset before each probe.
- **Memory-k fit trajectories:**
  - The agent plays each of the 25 held-out opponents for 100 episodes, with ε = 0.05 and geometric lengths. Evaluation seed as in §2, test_id = "g1fit".
  - Split by episode index: even-numbered episodes for fitting, odd-numbered for evaluation.
- **Memory-k model:**
  - Context = the last k realized joint actions, with explicit "start" padding for t < k.
  - Parameter = the realized-C frequency per context (MLE), clipped to [1e-6, 1−1e-6]. Contexts unseen in the fit half get 0.5.
- **The policy's own likelihood** of a realized action: q = (1−ε)·P(C) + ε·(1−P(C)).
- **Reported gap** = (LL_policy − LL_memory-k) per decision on the evaluation half, for k = 1 and k = 2.
- **Frequency rollouts:**
  - The agent plays the train pool (opponent drawn uniformly per episode), 1,000 episodes, ε = 0.05, geometric lengths, test_id = "g1freq".
  - Event at round t ≥ 1: realized (t−1) = DC with intended own action C at t−1, and realized (t) = CD.
  - Also reported: the h_ret-type event. Realized (t−2, t−1, t) = CD, DC, CD, with intended own action D at t−1.

## 6. G2: interchange intervention (run only if G1 passes; locked now, run later)

**[given]**
- **Standing labels:** computed by the CTFT standing rule on the realized history.
- **Direction:** difference of class means of hidden states (own standing good vs bad), fit on train-pool rollouts and evaluated on held-out-pool rollouts. Also report a logistic probe's held-out accuracy.
- **Pair constraint:** donor/recipient pairs MUST share identical last 2 joint actions.
- **(a)** Swap the projection onto the standing direction between pairs whose standing differs. Success = mean shift of P(C) toward the donor's behaviour ≥ 0.3.
- **(b)** Same standing, different raw history (identical last 2 rounds): |ΔP(C)| ≤ 0.1.
- **Controls:** norm-matched random direction (100 draws) and orthogonal-complement swap must each give |ΔP(C)| ≤ 0.1. The full-state swap is reported as the upper bound.
- **Tool validation (before interpreting the A2C GRU):** the BC-CTFT network passes (a) and (b). The BC-WSLS and BC-GTFT networks must FAIL (a) (shift < 0.1). The BC networks use the same GRU size and observation.

**[added]**
- **Hidden state** for history h_{0..t}: the GRU state after consuming the observation for round t, i.e. the state used to produce P(C) at round t+1.
- **Shift toward donor** = (P_patched − P_recipient) · sign(P_donor − P_recipient). Pairs with |P_donor − P_recipient| < 0.05 are excluded from (a) and counted separately.
- **ΔP(C) for (b) and the controls** = P_patched − P_recipient. Thresholds apply to the mean over pairs, as in (a). In addition, the mean |ΔP| is reported.
- **Interpretation scope:** standing labels are defined on the realized history, so "own standing bad" includes realized defections that were intended. That is the agent's own observational frame (§1).

## 7. Harness validation (scripted policies; no networks)

**[added]**
- **Regression against REPORT.md B2/B3:**
  - Deterministic cells must match exactly.
  - Stochastic cells must satisfy |new − old| ≤ 3·sqrt(SE_old² + SE_new²). Where the old SE is not stored, SE_old is taken as SE_new.
- **Sanity expectations, set by the requester before running:**
  - CTFT passes G0 (all parts) and G1.
  - WSLS fails G1 (difference = 0).
  - TFT fails G0.2 and G0.3 against TFT.
  - ALLC fails G0.4.
  - GTFT and the remaining WSLS results are reported only.
- **Discrepancies:** if an expectation fails, thresholds are not changed. The discrepancy is reported and diagnosed as either a harness bug or a wrong expectation.
