# PROTOCOL v4: BC-M3 fix, engineering search, full pipeline (2026-11-22/23)

**Outcome:**
- A learner config was selected and confirmed: PPO, γ = 0.9, lr = 3e-4.
- The main seeds were trained, and **G0 failed in 5/5 seeds**.
- Per the stop rule, G1 and G2 were not run on the main nets.
- Final claim: **G0 failed; no claim about standing can be made for these agents.**

## 1. Lock

| entry | SHA-256 / content | UTC |
|---|---|---|
| PROTOCOL_v4.md | `4ae16b6408cb1b312d0c7505a774d127f10f0c52125c35277c6ded3da07892ec` | 2026-11-22T16:37:31Z |
| v4.1 (LOCK.txt) | selected PPO, γ = 0.9, lr = 3e-4; no other changes | 2026-11-22T17:59:32Z |

**Analytic reference values R_\*** (D1 code; ε = 0.05, δ = 0.99; computed before the lock) [analytic]:

| reference | value | threshold |
|---|---|---|
| R_bestfixed = CTFT on the C2 pool | 2.4469 | **H-a ≥ 2.3969** |
| R_CTFT_vs_TFT | 2.5384 | **H-c ≥ 2.4884** |

R_\* was computed before writing the file, so that it is in the protocol before any training. The task listed the order as "lock → R_\*".

**Details added before the lock:**
- NetV4 uses the fused `nn.GRU`, with the same equations as before.
- Value normalisation by parallel Welford over all GAE targets.
- PPO minibatches are split by episode, and the value loss is not clipped.
- H-d is the C2-weighted mean Bernoulli entropy.
- Health-evaluation RNG `[seed, 71, k]`.
- W4: pairs are still evaluated on the held-out pool. The "train pool" in W4 is read as governing only the sampling stop rule, because W4 does not say it replaces held-out evaluation.
- BC-M3-balanced uses a weighting and oversampling schedule.

## 2. BC-M3: diagnosis and balanced control [trained]

**Diagnosis of the v3 BC-M3 net:**
- On held-out data, 286 states are ones where M3 and CTFT disagree. On those, the net agrees **1.00 with M3 and 0.00 with CTFT**. It is therefore a faithful memory-3 lookup, which contradicts the planner's "standing-like solution" interpretation.
- In v3 it passed G2-own at **m = 1, not m = 5–6.** On all 1,545 of those pairs, M3 and CTFT predict the same actions, and both predict that donor and recipient differ.
- So BC-M3's v3 "pass" was not a tool failure. At m = 1, a lookup and standing make identical predictions.

**BC-M3-balanced:**
- Fidelity: 1 round, weight W = 50, with about 170–180 extra disagreement episodes.

| seed | fidelity overall / on disagreement (n) | G1 diff | G2-opp: m, NS, (b) | G2-own: evaluable at m ≥ 2? | G2-own at m = 1: NS, (b) | verdict |
|---|---|---|---|---|---|---|
| 0 | 0.99999 / 1.000 (286) | 0.99 | 2, 1.000, 0.002 | **no** (0 gap pairs at m = 8 … 2) | 1.009, 0.002 | passes (at m = 1) |
| 1 | 0.99996 / 1.000 (269) | 0.99 | 2, 1.002, 0.000 | **no** | 1.006, −0.007 | passes (at m = 1) |
| 2 | 0.99998 / 1.000 (199) | 0.99 | 2, 1.001, 0.001 | **no** | 1.007, 0.002 | passes (at m = 1) |

Predicted vs observed:
- G1 ≈ CTFT: matched.
- G2-own not evaluable at suffix ≥ 3: matched (also not evaluable at m = 2).
- G2-opp (a) may pass: matched.
- G2-opp (b) fails: **not matched** ((b) ≈ 0).

**Implication:** the v3 tool *does* separate the lookup from standing, but only through **m_used**. BC-CTFT reaches m = 5–6, while BC-M3 falls to m = 1. The locked pass/fail rule does not use m, so wording rule W5 remains necessary. No threshold was changed.

## 3. Engineering search (seed 100) and confirmation [trained]

| alg | γ | lr | H-a | H-b | H-c | H-d | EV | pass |
|---|---|---|---|---|---|---|---|---|
| **PPO** | **0.9** | **3e-4** | **2.7946** | 1.1432 | 2.7443 | 0.049 | 0.594 | ✓ |
| PPO | 0.9 | 1e-3 | 2.7934 | 1.1468 | 2.7394 | 0.059 | 0.593 | ✓ |
| PPO | 0.95 | 3e-4 | 2.7854 | 1.1431 | 2.7299 | 0.097 | 0.519 | ✓ |
| A2C | 0.9 | 1e-3 | 2.7792 | 1.1436 | 2.7658 | 0.045 | 0.590 | ✓ |
| PPO | 0.95 | 1e-3 | 2.7757 | 1.1433 | 2.7456 | 0.111 | 0.519 | ✓ |
| A2C | 0.95 | 1e-3 | 2.7696 | 1.1454 | 2.7051 | 0.088 | 0.520 | ✓ |
| A2C | 0.9 | 3e-4 | 2.7146 | 1.1372 | 2.7052 | 0.063 | 0.586 | ✓ |
| A2C | 0.95 | 3e-4 | 2.6919 | 1.1333 | 2.6535 | 0.082 | 0.534 | ✓ |

- All 8 configs pass. Value normalisation fixed the critic: EV went from about 0 to 0.52–0.59.

Confirmation of the top-ranked config:

| seed | H-a | H-b | H-c | H-d | EV | pass |
|---|---|---|---|---|---|---|
| 101 | 2.7921 | 1.1437 | 2.7496 | 0.044 | 0.594 | ✓ |
| 102 | 2.7905 | 1.1376 | 2.7335 | 0.051 | 0.585 | ✓ |

**Selected: PPO, γ = 0.9, lr = 3e-4** (the first confirmed config).

## 4. Full pipeline: G0 (main seeds 0–4) [trained]

| seed | G0.1 vs CTFT | vs TF2T | vs TFT (agent-only) | partner-repair (exploratory) | G0.2 TFT/TF2T | warm-up failures (of 1,000) | G0.3 | G0.4 P(D) / ALLD | G0.1–G0.4 pass |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.922 | **0.339** | 0.944 | 0.911 | 0 / 0 | 1000 / 1000 | n/a | n/a / 0.011 | ✗ ✗ ✗ ✗ |
| 1 | 0.927 | **0.296** | 0.950 | 0.911 | 0 / 0 | 1000 / 1000 | n/a | n/a / 0.011 | ✗ ✗ ✗ ✗ |
| 2 | 0.929 | **0.361** | 0.949 | 0.911 | 0 / 0 | 1000 / 1000 | n/a | n/a / 0.012 | ✗ ✗ ✗ ✗ |
| 3 | 0.929 | **0.363** | 0.951 | 0.916 | 0 / 0 | 1000 / 1000 | n/a | n/a / 0.010 | ✗ ✗ ✗ ✗ |
| 4 | 0.924 | **0.235** | 0.946 | 0.919 | 0 / 0 | 1000 / 1000 | n/a | n/a / 0.013 | ✗ ✗ ✗ ✗ |

**G0 FAILED → STOP.** G1 and G2 were not run, and no standing claim is made.

Why G0 failed (descriptive, noise-free openings of the final checkpoints):
- All 5 seeds learned an **opening probe**: D, D in rounds 1–2 against every opponent.
  - vs TFT: `DC DD CD CC …`, then settles into permanent CC.
  - vs ALLC: defects forever.
  - vs TF2T: intermittent exploitation (`DC DC DD CD DC CC DC …`).
- This is close to Axelrod's Prober, and it fits the C2 pool, which contains ALLC and exploitable memory-one opponents.
- Consequences:
  - The locked G0.2 and G0.4(i) procedures need the first 10 noise-free rounds to be all CC. That never happens, so every trial fails the warm-up, and G0.3 and G0.4(i) have no valid trials.
  - G0.1 vs TF2T fails for a genuine reason: the agent exploits TF2T.
  - G0.4(ii) passes descriptively (cooperation vs ALLD ≈ 0.01).

Descriptive results (any stage):
- **G1 probe-history frequency** in the agents' own C2-weighted rollouts: own-error "DC → CD" events 12.6–16.8 per 1,000 rounds; h_ret-type events 20.6–32.3 per 1,000.
- **Memory-k log-likelihood gap** (nats/decision, pooled held-out): memory-1 0.152–0.163, memory-2 0.095–0.102. The named-OOD subset shows larger gaps (memory-1 ≈ 0.27). So the agents use more history than memory-2, which is consistent with a round-dependent opening.

## 5. Wall-clock, bugs, open issues, rerun

Wall-clock (s per 1e6 steps):
- A2C: about 23, with 8 jobs in parallel.
- PPO: about 95 with 8 parallel, about 59 with 2 parallel, about 94 with 5 parallel.
- One main PPO seed took about 47 min, and the 5 seeds ran in parallel.

**Bugs fixed after the lock: none.** The only tooling fix was to my wait/monitor shell script, which does not affect any result.

Open issues (all are your decision for v5):
1. **G0 assumes a cooperative opening.** For an agent that probes, own-error repair is not measurable under the locked warm-up rule. One possible fix is to start the warm-up after the first 2 consecutive CC rounds, or to teacher-force the warm-up history [assumption].
2. **TF2T exploitation is real.** Under the C2 pool, the learned optimum is exploitative toward forgivers. That is the target behaviour of the training distribution, not a bug.
3. **m_used is the separating statistic between lookup and standing (§2).** Consider making it part of the G2 criteria in a future version.
4. Engineering seeds 100–102 and pilots were used for health metrics only. No gate metric was computed on them.

Rerun:

```bash
cd experiments/ipd-standing
.venv/bin/python -I scripts/bc_m3_v4.py --diagnose
for s in 0 1 2; do .venv/bin/python -I scripts/bc_m3_v4.py --balanced --seed $s; done
for a in A2C PPO; do for g in 0.9 0.95; do for lr in 3e-4 1e-3; do .venv/bin/python -I scripts/search_v4.py --alg $a --gamma $g --lr $lr --seed 100; done; done; done
for s in 101 102; do .venv/bin/python -I scripts/search_v4.py --alg PPO --gamma 0.9 --lr 3e-4 --seed $s; done
for s in 0 1 2 3 4; do .venv/bin/python -I scripts/search_v4.py --alg PPO --gamma 0.9 --lr 3e-4 --seed $s --main; done
.venv/bin/python -I scripts/pipeline_v4.py --alg PPO --gamma 0.9 --lr 3e-4
```
