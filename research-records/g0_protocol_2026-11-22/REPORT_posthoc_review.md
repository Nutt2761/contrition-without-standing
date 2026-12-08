# REPORT: post-hoc checks for the mock ECTI-CIT review (M2, M4, M6)

**POST-HOC (reviewer-requested), not part of any locked verdict.**

- **What was run:** no training, no new locked hypotheses, no new rollouts; the experiments remain closed.
- **Code:** all numbers come from `experiments/ipd-standing/scripts/posthoc_review.py`. It reuses the chain code of `scripts/gate0_v8.py` unchanged; only its module globals `DELTA`/`EPS` are set per run. It also reuses the battery outputs in `runs/v6/battery_s{10..14}.json`.
- **Outputs:** `results/posthoc_review_{A,B,C,D}.json`.
- **Files left alone:** `LOCK.txt`, all protocol files and all `paper/` files.

Command:

```
OMP_NUM_THREADS=1 NPROC=9 .venv/bin/python -I scripts/posthoc_review.py      # A B C D
```

## Regression check (run first, δ = 0.99, ε = 0.05)

C2 exact ecology payoff:

| | target | value | within 1e-3 |
|---|---|---|---|
| CTFT | 2.4469 | 2.44688 | yes |
| R\* | 2.4428 | 2.44277 | yes |

**PASS.**

Re-summarising `results/gate0_v8.json` reproduces the earlier Gate 0 report:

| quantity | value |
|---|---|
| max Δ, q-family | 0.147 |
| max Δ, named strategies | 0.0036 |
| cooperable set | 156, max Δ 0.061 |
| Δ ≥ 0.10 | 4 |
| Δ ≥ 0.05 | 17 |

## A. Pool-level Gate 0 on C2 (review M4)

**Setup**
- **Objective:** one policy π maximising Σ_o w_o V(π|o) over the 26 C2 opponents with their training weights:
  - TFT, CTFT, WSLS, GTFT: 0.175 each.
  - ALLD: 0.10; ALLC: 0.05.
  - 20 random memory-one opponents `M1train00–19`: 0.0075 each.
- **Parameters:** ε = 0.05, δ = 0.99, start after 10 noise-free CC rounds, as in GATE0_v8.

**Decision-table notation:** a key `xy|zw` means own move x and opponent move y at t−2, then own z and opponent w at t−1.

| | δ = 0.99 | δ = 0.90 (part B) |
|---|---|---|
| best of 65,536 memory-two policies | **2.6459** | 2.6268 |
| best over S (CTFT + 256 standing q-strategies) | **2.5705** (q11000011) | 2.5985 (q11000011) |
| gap best_S − best_M2 | **−0.0755** | −0.0282 |
| arg-max memory-two policy (bits 0..15 → C=1) | 1000101001010000 (unique; 1 policy within 1e-12) | 0000101000010000 (unique) |
| R\*: V / rank among 65,536 / below best M2 | 2.4428 / 7,153 / 0.2032 | 2.4592 / 20,050 / 0.1676 |
| CTFT: V / rank among 257 S / rank if inserted among 65,536 M2 / below best S | 2.4469 / 27 / 6,642 / 0.1236 | 2.5112 / 39 / 6,531 / 0.0873 |
| TFT-ATFT (part D): V / rank among 65,536 | 2.4808 / 3,373 | 2.5343 / 3,150 |

**Arg-max memory-two decision tables** (C at the listed states, D at all others):

| δ | C at |
|---|---|
| 0.99 | CC\|CC, CD\|CC, CD\|DC, DC\|CD, DC\|DD |
| 0.90 | CD\|CC, CD\|DC, DC\|DD |

Full tables and the top 10 are in `posthoc_review_A.json` (`best_M2_table`, `top10_M2`) and `posthoc_review_B.json` (`pool_optimum`).

Top-3 over S, δ = 0.99:

| strategy | V |
|---|---|
| q11000011 | 2.5705 |
| q11000010 | 2.5332 |
| q11001011 | 2.5176 |

**One line:** on the C2 pool, the single best memory-two policy beats the single best standing strategy (gap −0.075 at δ = 0.99); neither R\* nor CTFT is the pool optimum.

## B. Discount sensitivity, δ = 0.90 (review M6)

The pool optimum at δ = 0.90 is in the right-hand column of the table in A. The per-opponent Gate 0 summary below uses the same 283-opponent space plus C2, and the same definitions as GATE0_v8:
- Δ_o = best_S − best_M2.
- Cooperable: V(CTFT) ≥ 2.0 and coop ≥ 0.5.
- Standing-favouring: cooperable and Δ ≥ 0.10.

| | δ = 0.99 (from `gate0_v8.json`) | δ = 0.90 |
|---|---|---|
| deterministic memory-one (16): max Δ | 0.000 (3e-14) | 0.000 (4e-15) |
| q-strategies (256): max Δ (arg) / mean Δ | 0.147 (q00000001) / 0.013 | 0.068 (q10000001) / 0.009 |
| named (11): max Δ (arg) / min Δ | 0.0036 (CTFT) / −0.236 | 0.0027 (CTFT) / −0.075 (Prudent Pavlov) |
| cooperable opponents: n / max Δ (arg) | 156 / **0.061** (q01100100) | 179 / **0.068** (q10000001) |
| # Δ ≥ 0.10 / # Δ ≥ 0.05 | 4 / 17 | 0 / 5 |
| standing-favouring opponents | 0 | 0 |
| A on C2 = Σ_o w_o max(0, Δ_o) | 0.0006 | 0.0005 |

**One line:** at δ = 0.90, max Δ over cooperable opponents is 0.068 (vs 0.061), with no standing-favouring opponent.

### Exact objective used by Gate 0 and by parts A–C, and how PPO differs

- **Per-round payoff:** u(own, opp) with T = 5, R = 3, P = 1, S = 0, on *realised* moves. Each player's intended move is flipped independently with probability ε (execution noise, both players).
- **Initial state:** a point mass at the joint FSM state reached after 10 noise-free CC rounds. For example, memory-two history CC,CC; CTFT standing good/good; memory-one opponent last outcome CC. Noise applies from the first evaluated round, t = 0.
- **Value:**

  V(π|o) = (1 − δ) Σ_{t≥0} δ^t E[u_t]

  - It is computed exactly as (1 − δ) [(I − δM)^{-1} r]_{x0} on the reachable product chain.
  - The normalisation (1 − δ) puts V on the per-round payoff scale.
  - The pool value is Σ_o w_o V(π|o) with the C2 weights above.
- **PPO training** (`ipd_standing/pg_v4.py`) optimises a different objective:
  1. Episodes start at round 0 with no warm-up; the GRU gets a start token.
  2. Episode length L ~ Geometric(1 − 0.99), truncated at 300 rounds.
  3. Returns are discounted with γ = 0.9 within the episode. When an episode ends naturally (L ≤ 300) the bootstrap value is 0. Only for truncated episodes is the next state's critic value used.
  4. Advantages use GAE with λ = 0.95. Rewards are divided by 5, and the critic uses a running normalisation.
  5. The objective is therefore approximately E Σ_{t<L} γ^t u_t. Ignoring the truncation, this equals a per-round discount of γ·δ = 0.9 × 0.99 = 0.891, applied from round 0 rather than after a warm-up. The policy gradient is also estimated through the critic and GAE (biased for λ < 1).
- **Neither δ matches PPO's objective:** Gate 0's δ = 0.99 and this check's δ = 0.90 both differ from it. δ = 0.90 is the closer of the two (0.891).

## C. Monte Carlo cross-check of the exact values (review M6)

**Design**
- **Strategies (6):** CTFT, R\*, TFT, WSLS, GTFT (generosity 1/3), TFT-ATFT.
- **Opponents (5):** TFT, WSLS, GTFT, ALLD, M1train00.
- **Conditions:** δ ∈ {0.90, 0.99} × ε ∈ {0.01, 0.05}, giving 120 cells with **20,000 episodes each**.
- **Simulator:** an independent vectorised numpy simulator, not the `gate0_v8` chain builder.
  - Same start state (after 10 noise-free CC rounds).
  - Episode length is geometric (continue with probability δ).
  - The estimate is (1 − δ) × the sum of realised payoffs, which is unbiased for V.
- **Exact values:** `gate0_v8.V` at the same δ and ε.

| δ | ε | cells | max \|MC − exact\| | 95% CI coverage | max SE |
|---|---|---|---|---|---|
| 0.90 | 0.01 | 30 | 0.057 | 0.800 | 0.020 |
| 0.90 | 0.05 | 30 | 0.056 | 0.933 | 0.019 |
| 0.99 | 0.01 | 30 | 0.044 | 0.933 | 0.021 |
| 0.99 | 0.05 | 30 | 0.036 | 1.000 | 0.020 |
| **all** | | **120** | **0.057** | **0.917** (10 outside) | max \|z\| 3.01 |

**Follow-up** (stored in `posthoc_review_C.json` as `followup_outside_cells`):
- The 10 cells outside their CI were re-simulated with 200,000 episodes and fresh seeds.
- All 10 are now inside the 95% CI.
- Max \|diff\| = 0.0064, max \|z\| = 1.47.

**One line:** Monte Carlo agrees with the exact values within sampling error. 91.7% coverage at 20k episodes, and all outlying cells converge at 200k.

## D. TFT-ATFT (Yi, Baek & Choi 2017) vs R\* (review M2)

**Source:** Yi, S. D., Baek, S. K. & Choi, J.-K. (2017). Combination with anti-tit-for-tat remedies problems of tit-for-tat. *J. Theor. Biol.* 412, 1–7. doi 10.1016/j.jtbi.2016.09.017.
- I read the arXiv 1610.07406v1 HTML full text via a fetch agent: Sections 1–5 and Appendix A.
- I did not check the journal version or the figures.

**Definition**
- The paper says TFT-ATFT "normally uses TFT but shifts to ATFT upon recognizing her own error" (Sec. 5).
- It returns to TFT when mutual cooperation is restored, or when the opponent defects twice in a row (Sec. 3, Abstract).
- The paper gives it as a **memory-two strategy** (Table 1). A state is (A_{t−2}A_{t−1}, B_{t−2}B_{t−1}), where A is the focal player and B the opponent. Initial moves are not specified ("irrelevant" for long-run averages), and errors are execution errors with rate e.
- This table is implemented exactly as `TFTATFT_TABLE` in the script:

| (A_{t−2}A_{t−1}, B_{t−2}B_{t−1}) | TFT-ATFT | R\* |
|---|---|---|
| (CC, CC) | C | C |
| (CC, CD) | D | D |
| (CC, DC) | C | C |
| (CC, DD) | D | D |
| (CD, CC) | **D** | C |
| (CD, CD) | C | C |
| (CD, DC) | C | C |
| (CD, DD) | **D** | C |
| (DC, CC) | C | C |
| (DC, CD) | **D** | C |
| (DC, DC) | C | C |
| (DC, DD) | C | C |
| (DD, CC) | **D** | C |
| (DD, CD) | C | C |
| (DD, DC) | C | C |
| (DD, DD) | **D** | C |

**Implementation checks**
- **Own-error path (paper Eq. 15):** under this table, (CD,CC) → (DD,CD) → (DC,DD) → (CC,DC) → (CC,CC). This reproduces the paper's sequence, and all 8 states in the paper's TFT-recurrent set (Eq. 14) act as TFT.
- **R\* table:** the script's R\* matches the `analyze_v7.RSTAR` table on all 340 suffixes (assert).

**Results** (same procedure as `paper/posthoc/boerlijst_compare.py`: 10 CC warm-up + suffix; agent action = battery mean ≥ 0.5; natural set = freq ≥ 10 per 1e5):

- Memory-two states where TFT-ATFT and R\* differ: **5 of 16**. In all five TFT-ATFT plays D and R\* plays C: (CD,CC), (CD,DD), (DC,CD), (DD,CC), (DD,DD).
- Battery suffixes where they differ: **106 of 340**; 26 of these are in D\*. The full list is `suffixes_differ` in `posthoc_review_D.json`. All 106 end in one of the five states above. The 1- and 2-round ones are:
  - DC
  - CC DC, CD DD, DC CD, DC DC, DD DD

**Agent agreement, seeds 10–14** (existing battery outputs, no new rollouts):

| seed | n natural | n differ on natural | TFT-ATFT: natural / all 340 / differ-set (all) / differ-set ∩ natural | R\*: natural / differ-set ∩ natural | natural-frequency share of differ-set |
|---|---|---|---|---|---|
| 10 | 289 | 96 | 0.637 / 0.650 / 0.019 / 0.021 | 0.955 / 0.979 | 0.334 |
| 11 | 281 | 93 | 0.644 / 0.665 / 0.019 / 0.022 | 0.961 / 0.978 | 0.340 |
| 12 | 284 | 94 | 0.641 / 0.659 / 0.009 / 0.011 | 0.965 / 0.989 | 0.333 |
| 13 | 286 | 94 | 0.668 / 0.685 / 0.000 / 0.000 | 0.997 / 1.000 | 0.319 |
| 14 | 284 | 94 | 0.648 / 0.668 / 0.009 / 0.011 | 0.972 / 0.989 | 0.308 |

**C2 ecology payoff (exact, ε = 0.05, after 10 CC):**

| | δ = 0.99 | δ = 0.90 |
|---|---|---|
| TFT-ATFT | **2.4808** | 2.5343 |
| CTFT | 2.4469 | 2.5112 |
| R\* | 2.4428 | 2.4592 |

**Verdict:** R\* and TFT-ATFT are **distinct**. They differ on 5 of 16 memory-two states, on 106 of 340 suffixes, and on 93–96 natural-set suffixes per seed (> 5). On the disagreement set the agents follow R\* (0.98–1.00), not TFT-ATFT (0.00–0.02).
