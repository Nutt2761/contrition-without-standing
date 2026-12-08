# PROTOCOL v8-A.1 (LOCKED)

v8-A.1 = PROTOCOL_v8A (`409b619c…ed9e`) with the changes below. The v8A files are untouched. This file's SHA-256 is appended to `LOCK.txt`.

- **[given]**: requester text.
- **[added]**: a detail I fixed before locking.

## CHANGELOG

These changes were triggered **only by the BC/control results** in REPORT_v8A_tool.md. They were made **before any agent hidden state was analysed**: no seed 0–14 has been touched under v8-A.

| id | change | trigger |
|---|---|---|
| A1.1 | Primary suffix set = L = 4 only (256 suffixes) ∩ the v7 TFT-context natural set. L = 1–3 become descriptive only. | SHORTGATE's 4-round window saw one context round under L = 3 (a planner design error flagged before the v8A lock). |
| A1.2 | A breadth criterion is added to H_A1 and H_A2. | The behavioural effect under test (v7 H_ctx(b)) is broad, while SHORTGATE passed on only 10–12 suffixes. |
| A1.3 | Negative controls: BC-RSTAR (reused), BC-SHORTGATE (reused), plus a new non-BC SHIFT-4. | A BC net carried context beyond its teacher's window on rare teacher-forced histories. |
| A1.4 | Two descriptive checks: BC fidelity to the teacher on the exact analysed cells, and the count of analysed cells on which each negative teacher is context-dependent. | Same |
| A1.5 | STOP rule restated. | — |

## A1.1 Suffixes [given]

- **Primary:** L = 4 only (256 suffixes), intersected with the TFT-context natural set (≥ 1 per 10⁴ rounds).
- **Descriptive:** L = 1–3.

[added]
- For agents, the natural set comes from `runs/v6/battery_s{seed}.json`.
- For controls, it comes from their own C2-pool rollouts, as in v8A §2.
- The k-curve and "intervene at suffix step 1/2" descriptives use the L = 4 primary set.
- The by-L persistence descriptive still covers L = 1..4.

## A1.2 Breadth criterion [given]

Usable cells (gap ≥ 0.2) must cover ≥ 50% of the analysed natural L = 4 suffixes in that seed.

All other H_A1/H_A2 criteria are unchanged:
- NS ≥ 0.7
- random |NS| ≤ 0.2
- orthogonal-complement NS ≤ 0.3
- invariance ≤ 0.1
- ≥ 4/5 seeds
- each criterion must hold for both the pair-averaged and the suffix-averaged value

[added]
- **Breadth** = (number of analysed natural L = 4 suffixes that are "included", i.e. that have ≥ 20 of their 100 pairs with |P_full − P_rec| ≥ 0.2) ÷ (number of analysed natural L = 4 suffixes). It must be ≥ 0.50.
- A test that is not evaluable has breadth 0.

## A1.3 Controls [given]

| control | build | expected |
|---|---|---|
| BC-GATED (positive) | reused from v8A | pass |
| BC-RSTAR (negative) | reused from v8A | not pass |
| BC-SHORTGATE (negative, window 4) | reused from v8A; with L = 4 its teacher is context-independent on every analysed suffix (verified and reported) | not pass |
| SHIFT-4 (negative, non-BC) | hand-constructed; no training | not pass |

SHIFT-4 is a recurrent model whose hidden state is exactly the one-hot encoding of the last 4 joint actions: a 16-dimensional shift register. Its readout is the SHORTGATE teacher rule. After any L = 4 suffix its state is identical across contexts, so it must yield no usable cells.

[added] SHIFT-4 construction [constructed]:
- **State:** 4 slots × 4 one-hot entries, (CC, CD, DC, DD) in (own, opp) order. Slot 1 is the most recent round.
- **Start state:** all zeros (empty slots).
- **Update on an observation x:** if x is the first-round flag, the state is unchanged. Otherwise, new state = [onehot(x), old slots 1–3].
- **Readout:** a slot is decoded to argmax(entries) when its max entry is ≥ 0.5; otherwise the slot is empty.
  - SHORTGATE rule: D if all 4 slots are filled and the opponent defected in every one of them.
  - Otherwise R\*: D iff slot 1 = (C, D) and own(slot 2) = C, where an empty slot counts as C. An empty slot 1 gives C.
  - This decoding also defines the readout for intervened (non-one-hot) states.
- **Interface:** the same as the BC nets (`gru(X, h0)`, `step`, `hidden_seq`, `p_from_hidden`).
- **Seeds:** it is deterministic, so it is evaluated with RNG seeds 0, 1, 2 (contexts and natural-set rollouts), for parity with the BC controls.

**Tool validation passes iff** BC-GATED passes in 3/3 seeds, AND each negative control (BC-RSTAR, BC-SHORTGATE, SHIFT-4) does not pass in 3/3 seeds.

## A1.4 Descriptive checks [given]

- BC fidelity to the teacher on the exact analysed context × suffix cells.
- The number of analysed cells on which each negative teacher is context-dependent. This should be 0 for L = 4.

[added]
- **Fidelity on analysed cells:**
  - Over the test-split context histories (TFT and ALLD) × the analysed natural L = 4 suffixes.
  - Agreement = 1[net P(C) > 0.5] == 1[teacher P(C) > 0.5], with the teacher evaluated on the realized context history + suffix.
- **Teacher context dependence:**
  - Computed over the same 100 H_A1 donor–recipient pairs × the analysed suffixes.
  - A cell counts if the teacher's action after (donor context history + S) differs from its action after (recipient context history + S).

## A1.5 STOP rule [given]

- If GATED fails the new criteria, or any negative control passes: STOP. The tool is not validated under v8A.1; report it and propose nothing further.
- If the tool is validated: report it and STOP. Agent seeds are analysed only after the user replies "run confirmatory".
- After that reply: follow PROTOCOL_v8A Part 3 with the v8A.1 changes. Confirmatory seeds 10–14 come first and are written up before the exploratory seeds 0–9 are run.
