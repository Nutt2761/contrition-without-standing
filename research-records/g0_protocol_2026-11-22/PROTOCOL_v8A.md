# PROTOCOL v8-A: causal test of context gating of the repair rule (LOCKED)

This file was locked before any trained agent's hidden states were touched. Its SHA-256 is appended to `LOCK.txt`, and earlier files are untouched.

The structure follows an OSF preregistration.

- **[given]** marks requester text.
- **[added]** marks a detail I fixed before locking.

## 1. Hypotheses [given]

Background: v7 showed that, under identical teacher-forced suffixes, mean P(C) is 0.81–0.87 after a natural TFT warm-up but 0.00–0.04 after 10 natural rounds against ALLD. The question here is whether a low-dimensional hidden-state variable causally carries this context gating.

- **H_A1 (primary; inserting hostility):** with the ALLD context as donor and the TFT context as recipient, swapping the projection onto the context direction d moves the network's P(C) most of the way toward its donor-state behaviour, with controls passing.
- **H_A2 (secondary; inserting friendliness):** the same test with the TFT context as donor and the ALLD context as recipient.

Each hypothesis requires the criteria in §6 to hold in ≥ 4/5 confirmatory seeds.

## 2. Design [given]

**Contexts:**
- **TFT context:** a natural warm-up against TFT, noise-free, that ends at the first 10 consecutive CC rounds (v5 rule; at most 60 rounds).
- **ALLD context:** 10 natural rounds against ALLD, noise-free.

**Context-end state:** h_end = the GRU hidden state at the end of the context, before any suffix.

**Suffixes:**
- The primary analysis uses only suffixes of length L ∈ {3, 4} (64 + 256 = 320). That way, the last two joint actions that R\* needs lie entirely inside the identical teacher-forced suffix.
- Suffixes are restricted to the v7 natural set: the TFT-context natural filter, ≥ 1 per 10⁴ rounds.
- L = 1 and L = 2 are descriptive only.
- P(C) is read after the last suffix step.

**Direction:** d = normalise(mean h_end[ALLD] − mean h_end[TFT]), computed on the fit split. Interventions use test-split states only.

**Intervention:** at the end of the context, replace the recipient's projection onto d with the donor's projection, then run the suffix.
- P_rec: the recipient run unmodified.
- P_full: the recipient's full state replaced by the donor's full state.
- P_int: the recipient after the projection swap.

**Normalised shift:**
- NS = (P_int − P_rec) / (P_full − P_rec).
- NS is computed over suffix × pair cells with |P_full − P_rec| ≥ 0.2.
- Each suffix needs at least 20 donor–recipient pairs made of distinct warm-ups.
- Pair-averaged and suffix-averaged values are both reported, and a pass requires both.

[added] Exact procedure:
- **Warm-ups:** per network, 100 per context. RNG `default_rng([net_seed, 401, ctx, j])` with ctx = 0 (TFT) or 1 (ALLD), j = 0..99. j < 50 is the fit split; j ≥ 50 is the test split. Actions are sampled from the policy.
  - A TFT warm-up that fails to reach 10 CC within 60 rounds is excluded, and the exclusion rate is reported.
  - ALLD contexts always complete.
- **h_end:** the output of `hidden_seq` after the full context's realized history. This is the state that would produce P(C) for the next round.
- **Suffix run:** the suffix observations are fed from the (possibly modified) h_end with the network's GRU, and P(C) is read after the last suffix observation (same as the v6/v7 battery).
- **Pairs:** with the 50 test donors and 50 test recipients indexed 0..49, the pairs are (donor i, recipient i) and (donor i, recipient (i+1) mod 50). That gives 100 pairs per suffix, all from distinct warm-ups. If exclusions leave n < 50 test states in a context, indices run mod n.
- **Suffix inclusion:** a suffix enters the NS analysis iff ≥ 20 of its 100 pairs pass the gap filter.
  - Pair-averaged NS = mean over all included cells.
  - Suffix-averaged NS = mean over included suffixes of each suffix's mean NS.
- **Not evaluable:** if no suffix is included, the test counts as **not evaluable**, i.e. not passing.
- **Natural set:**
  - For agents: from `runs/v6/battery_s{seed}.json` (the TFT-context natural filter).
  - For BC controls: computed the same way, from each control's own rollouts against the C2 pool (20,000 episodes, ε = 0.05, RNG `[seed, 212]`, procedure as in v6 §A).

## 3. Sampling plan [given]

- **Confirmatory:** seeds 10–14, whose internal states have never been analysed.
- **Exploratory:** seeds 0–9, run only after the confirmatory results are written.
- No agent is retrained.
- The only networks trained here are the BC controls (§7).

## 4. Variables

- **Dependent:** P(C) after the suffix; NS.
- **Manipulated:** the context (TFT vs ALLD) and the intervention type (projection swap on d, random direction, orthogonal complement, full swap, k-dimensional subspace).
- **Fixed:** checkpoints (v4.1 config, final checkpoint), observation encoding, and suffix set.

## 5. Analysis plan

[given] For each hypothesis and network:
- the mean NS of the d-projection swap;
- the **random-direction control:** 100 norm-matched random directions;
- the **orthogonal-complement control:** h = h_rec + (I − ddᵀ)(h_don − h_rec);
- **invariance:** swap the d-projection between two TFT-context test states, and measure ΔP(C) = P_int − P_rec over all included-set suffixes, with no gap filter.

[added] Statistics:
- **Random control:** per draw, mean NS over the same cells as the main test (pair-averaged and suffix-averaged). The statistic is the mean over the 100 draws of |mean NS|. Unit random directions, RNG `[net_seed, 402]`. They are norm-matched to d by construction, since d is a unit vector.
- **Orthogonal-complement control:** pair-averaged and suffix-averaged mean NS over the same cells.
- **Invariance pairs:**
  - For H_A1: TFT test state i with TFT test state (i+1) mod 50, and i with (i+2) mod 50, giving 100 pairs. All natural L ∈ {3, 4} suffixes. Pair-averaged and suffix-averaged mean |ΔP|.
  - For H_A2: the same, using ALLD test states.
- **Descriptive measures (non-gating):**
  - NS for a k-dimensional subspace, k ∈ {1, 2, 4, 8}.
    - U_k = the first k columns of an orthonormal basis made of d followed by the top principal components of the pooled fit-split h_end after projecting out d. So k = 1 is d.
    - Swap: h = h_rec + U_k U_kᵀ (h_don − h_rec).
  - NS by suffix length L = 1..4 (persistence), on the natural set at each length.
  - NS when the intervention is applied after suffix step 1 or 2 instead of at the context end. The donor state is taken at the same suffix step. L ∈ {3, 4}.
  - Linear-probe accuracy for context (logistic regression on h_end, fit split → test split), labelled "not evidence of mechanism".

## 6. Inference criteria [given]

A hypothesis passes in a seed iff all of the following hold, under both averages:
- mean NS ≥ 0.7, AND
- random-direction mean |NS| ≤ 0.2, AND
- orthogonal-complement mean NS ≤ 0.3, AND
- invariance mean |ΔP(C)| ≤ 0.1.

Each hypothesis is supported iff it passes in ≥ 4/5 seeds.

**Claim mapping:**

| result | claim |
|---|---|
| A1 and A2 pass | "a low-dimensional context variable causally gates the repair policy (both directions)" |
| A1 only | "inserting the hostile-context component suffices to suppress repair; the reverse is not shown" |
| A1 fails, but some k ≤ 8 reaches NS ≥ 0.7 (descriptive) | "context gating is carried by a distributed representation [exploratory]" |
| otherwise | "gating not localised by linear interventions" |

## 7. Tool validation: a gate before any agent analysis [given]

The controls are BC GRU-64 networks, 3 seeds each, using the same observation encoding and the same BC recipe as before (v2 C7). Fidelity must be ≥ 0.98 action agreement on held-out rollouts that include ALLD episodes.

| control | teacher | expectation |
|---|---|---|
| **BC-GATED** (positive) | Defect if, after ≥ 6 rounds, the opponent's cumulative cooperation rate is < 0.3; otherwise play R\* | must PASS the H_A1 criteria |
| **BC-RSTAR** (negative) | Pure R\* | no cells pass the gap filter, or NS < 0.3; must NOT pass |
| **BC-SHORTGATE** (negative, short memory) | Defect if the opponent defected in each of the last 4 rounds; otherwise R\* | must NOT pass |

If the controls do not behave as expected, STOP: the tool is not validated. Report it and do not analyse agents.

[added]
- **Teachers on realized history:**
  - R\*: defect iff the last round is (own C, opponent D) and the own move two rounds back is C. Rounds before the start count as C, and the first round is C.
  - GATED: "after ≥ 6 rounds" means the history length is n ≥ 6. The rate is the opponent's C count divided by n over the whole history.
  - SHORTGATE: needs n ≥ 4.
- **BC recipe (v2 C7):**
  - Training: teacher vs the v2 train pool (uniform), 3,000 episodes, RNG `[bc_seed, 31]`; soft-target cross-entropy, Adam 1e-3, 30 epochs. BC seeds 0, 1, 2.
  - Fidelity: teacher vs the held-out pool plus ALLD, 40 episodes per opponent, ε = 0.05, RNG `[bc_seed, 32, opp]`, where ALLD gets opponent index 25.
  - If fidelity is < 0.98, one retry is allowed with 9,000 episodes and 60 epochs, and it is logged. If fidelity is still < 0.98, that control is "unusable", which counts as the tool not being validated.
- **Pass/fail counts:** tool validation requires BC-GATED to pass H_A1 in 3/3 seeds, and BC-RSTAR and BC-SHORTGATE to not pass in 3/3 seeds. H_A2 is also reported for the controls (descriptive).
- **Anticipated risk, recorded with no change to the criteria:** SHORTGATE inspects the last 4 rounds. With an L = 3 suffix, one context round remains visible to it: ALLD context → opponent D; TFT context → opponent C. So for L = 3 suffixes in which the opponent defects in all 3 suffix rounds, SHORTGATE's action still depends on the context, and the "must NOT pass" expectation might not hold. If it does pass, the locked STOP rule applies.

## 8. Exclusions

- TFT warm-ups that fail to reach 10 CC within 60 rounds are excluded, and their rate is reported.
- No other exclusions.

## 9. Deviations policy

- Nothing changes after the lock.
- Bug fixes are allowed only for deviations from this text. They are logged in the report, and the affected parts are rerun.
- Part 2 (BC controls plus tool validation) is reported. Then all work STOPS until the user replies "run confirmatory". The confirmatory results (seeds 10–14) are written before the exploratory seeds 0–9 are run.
