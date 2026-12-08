# PROTOCOL v2.1: pre-declared pilot lr change (LOCKED)

v2.1 amends `PROTOCOL_v2.md` (SHA-256 `3e653508bdbe1d607713f6d5471b91715c61f73c93813e4a9ebd866498bec757`). Only the item below changes; everything else in v2 is identical.

## CHANGELOG

| id | change | trigger |
|---|---|---|
| C10 | A2C learning rate 3e-4 → **1e-3** (C8). Re-pilot on **seed 98**, which is excluded from all analyses. | The v2 C9 health criterion failed on pilot seed 99. Over the last 1e6 steps, reward vs TFT was 1.486 (needs ≥ 2.5) and reward vs ALLD was 1.083 (needs ≤ 1.2). This is the single lr change that C9 permits. |

## Rationale (written before the seed-98 run)

- **The agent converged to near-ALLD play.** Reward per opponent matched ALLD's: vs GTFT 2.52 (ALLD gets 2.46), vs WSLS 2.86 (ALLD 2.93), vs ALLC 4.61. Entropy fell from 0.64 to about 0.22.
- **The critic was still far from fit at the end:** value loss about 300 (scaled units). Gradient norms of 17–130 exceed the 0.5 clip on essentially every update, so the effective step size is proportional to lr.
- **1e-3 was chosen over 1e-4 for that reason.** The critic, and with it the reciprocity advantage, looks under-trained within the 1e7-step budget, and a smaller lr would slow it further.
- **What this rationale does not cover:** it is a choice between the two pre-declared values, not a tuning search.
- **If seed 98 also fails health,** no further change is permitted under v2. The outcome is reported, and any next step requires a new protocol version decided by the requester.
