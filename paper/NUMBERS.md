# NUMBERS.md: every number in `draft.md` and where it comes from

Path abbreviations:
- `RR` = `research-records/g0_protocol_2026-11-22/`
- `EX` = `experiments/ipd-standing/`
- `PH` = `paper/posthoc/boerlijst_compare.json`, produced by `paper/posthoc/boerlijst_compare.py`. It is POST-HOC and enters no locked verdict.

All values were copied from these files. None was recomputed, except the PH values (new, post hoc, labelled as such) and the figure renderings, which read the same JSON files.

## Setup (Methods §3.1–3.2)

| number | source |
|---|---|
| T=5, R=3, P=1, S=0; ε_train = 0.05; δ = 0.99; observation = realized joint action + first-round flag | RR/PROTOCOL.md §1 |
| GRU hidden size 64 | RR/PROTOCOL.md §1 |
| truncation at 300 rounds; 64 parallel episodes; entropy 0.01→0.001; gradient clip 0.5; reward/5 | RR/PROTOCOL_v2.md C8; PROTOCOL_v4 W1 |
| GAE λ = 0.95 | RR/PROTOCOL_v3.md V1 |
| C2 weights: 17.5% ×4, ALLD 10%, ALLC 5%, 0.75% ×20 | RR/PROTOCOL_v3.md V2 |
| PPO clip 0.2, 4 epochs × 4 minibatches, value normalisation, 3e7 steps | RR/PROTOCOL_v4.md W1 |
| selected PPO, γ = 0.9, lr = 3e-4; 8-run grid; confirmed on seeds 101/102 | RR/LOCK.txt v4.1 entry; RR/REPORT_v4.md §3 |
| health H-a ≥ 2.3969, H-c ≥ 2.4884, H-b ≤ 1.2, H-d ≤ 0.4 | RR/PROTOCOL_v4.md W2 |
| seed roles: 90–102 engineering/pilot; 0–4 exploratory; 5–9 and 10–14 confirmatory | RR/PROTOCOL_v3 V2, v4 W1, v5 X8, v7 §2 |
| GTFT generosity 1/3 | RR/PROTOCOL.md §2; EX/ipd_standing/policies.py `G` |

## Protocol history (Methods §3.6, Fig. 2, Appendix A)

| number | source |
|---|---|
| all SHA-256 values and UTC lock times | RR/LOCK.txt |
| CTFT fails v1 G0.1 vs TFT: 0.667–0.694 | RR/REPORT.md §4 |
| BC-CTFT G2-own failure in 1/3 seeds (v2) | RR/REPORT_v2.md §4 |
| v2/v3 pilots failed health | RR/REPORT_v2.md §5; RR/REPORT_v3.md §4 |
| v4: 1000/1000 warm-ups failed; opening (D, D) | RR/REPORT_v4.md §4 |
| v5 scope statement (verbatim) | RR/PROTOCOL_v5.md "Scope statement" |
| WSLS context 0/100 completed, every seed | RR/REPORT_v7.md §4 |

## G0 / G1 (Results §4.1–4.2, Fig. 3, Table 1)

| number | source |
|---|---|
| warm-up completion 1000/1000, median 13 rounds | RR/REPORT_v5.md §3; EX/runs/pipeline_v5_confirmatory.json `G0_per_seed.*.warm` |
| G0.1 vs CTFT 0.900–0.933 | RR/REPORT_v5.md §3 table; JSON `g01_ctft` |
| G0.1 vs TFT, agent-only noise, 0.936–0.951 | same; `g01_tft_agentonly` |
| G0.2 vs TFT and CTFT 0.997–1.000 | same; `g02_TFT`, `g02_CTFT` |
| G0.3 0.997–0.999 | same; `g03` |
| G0.4(i) 0.875–0.973 (Table 1: 0.88–0.97) | same; `g04i_pd` |
| G0.4(ii) 0.010–0.012 | same; `g04ii_alld` |
| TF2T mutual CC 0.094–0.336 (descriptive) | RR/REPORT_v5.md §3 "desc: vs TF2T" |
| agent defection rate vs TF2T 0.58–0.74 (0.575–0.741) | RR/REPORT_v5.md §3 descriptive table |
| TFT, both players noisy, 0.910–0.927 | RR/REPORT_v5.md §3 "vs TFT 2-sided" |
| G1 diffs 0.004, 0.016, −0.000, 0.009, 0.004; P(C) ≈ 0.98–1.00 | RR/REPORT_v5.md §3 G1 table |
| memory-k gap at k = 3: 0.070–0.080 | RR/REPORT_v5.md §3 descriptive table |

## H_IS and battery (Results §4.2)

| number | source |
|---|---|
| D_IS/CTFT = 53 suffixes; ∩ natural 47–49 (primary seeds) | RR/REPORT_v6.md §1–2 |
| IS 0.367–0.479; CTFT 0.521–0.633 on that set | RR/REPORT_v6.md §2 |
| natural set 284–289 of 340 | RR/REPORT_v6.md §1 |
| CTFT best on natural set: 0.858 [0.843, 0.875] | RR/REPORT_v6.md §3 |
| CD DC CD: frequency 2,672 per 10⁵ rounds (≈ 27 per 10³); P(C) 0.991 | RR/REPORT_v6.md §4 |
| P(C) by last two rounds: CC CD 0.06, CD CD 0.12, DD CD 0.79, DC CD 0.87, …DD ≥ 0.998 | RR/REPORT_v6.md §4 |
| 7–25% of pairs with \|ΔP\| > 0.2 (natural, seeds 5–9: 0.073–0.252) | RR/REPORT_v6.md §5 |

## H*_main, H_ctx, ecology (Results §4.3, Table 2, Figs. 4–6)

| number | source |
|---|---|
| \|D\*\| = 42; ∩ natural 34–36 | RR/REPORT_v7.md §1; EX/results/v7_confirmatory.json `D_star_size` |
| per-seed R\* 0.955/0.961/0.965/0.997/0.972; D\* R\*/CTFT values | RR/REPORT_v7.md §2; JSON `per_seed.*.cand` |
| Table 2 locked rows (means, ranges, log-likelihoods) | RR/REPORT_v7.md §3; EX/results/v7_confirmatory.json `table`; regenerated in paper/figures/tables_generated.md |
| IS on D\* range 0.528–0.667; TFT/GTFT 0.592–0.620 | EX/results/v7_confirmatory.json `table` (ranges not printed in REPORT_v7) |
| TFT-context P(C) 0.808–0.865; ALLD 0.000–0.040; differences 0.775–0.855 | RR/REPORT_v7.md §4 |
| R\* agreement after ALLD context 0.08–0.14 | RR/REPORT_v7.md §4 |
| CTFT context 0.955–0.997; GTFT context 0.954–0.990; GTFT drop 0.31–0.39 | RR/REPORT_v7.md §4 table |
| C2 payoff: R\* 2.4428, CTFT 2.4469 | RR/REPORT_v7.md §5; EX/results/v7_ecology.json `pool_weighted_C2` |
| R\* margins vs TFT +0.245, WSLS +0.255, Prober +0.138; CTFT margins vs ALLD +0.582, GRIM +0.523, memory-one +0.202…+0.772 | RR/REPORT_v7.md §5; v7_ecology.json `RSTAR_beats_CTFT`, `CTFT_beats_RSTAR` |
| Fig. 6 per-opponent payoffs | EX/results/v7_ecology.json `enumerated` |

## Post-hoc Boerlijst comparison (Results §4.4) [POST-HOC]

| number | source |
|---|---|
| definitions; q-vectors for cTFT, Pavlov, Remorse; Prudent Pavlov description; pages 281–293 | Boerlijst et al. 1997, full text (copy from homepage.univie.ac.at/Karl.Sigmund/JTB97a.pdf, pp. 282–283, 286, 291–292) |
| rules differing from R\*: CTFT 42, Remorse 84, Pavlov/WSLS 127, Prudent Pavlov 169 | PH `rule_vs_RSTAR_n_differ` |
| Remorse agreement: natural 0.723–0.754, all 0.726–0.762, D\* 0.028–0.167 | PH `summary.REMORSE` |
| Prudent Pavlov: natural 0.444–0.468, all 0.482–0.512, D\* 0.139–0.278 | PH `summary.PPAVLOV` |

## Exploratory (Results §4.5, Table 3)

| number | source |
|---|---|
| G2-opp NS 0.08–0.15; G2-own NS 0.21–0.46; orthogonal 0.45–0.91 | RR/REPORT_v5.md §4 |
| probes: BC-WSLS 0.96 (0.67) / 0.93–0.94 (0.65); BC-GTFT 0.98 (0.95) / 0.986 (0.55) | RR/REPORT_v2.md §4 "Descriptive probes" |
| BC fidelity 1.000; GTFT KL 0.00013 | RR/REPORT_v2.md §4 |
| BC-M3 agrees with CTFT on 99.93% | RR/REPORT_v3.md §3 |
| Table 3: BC-CTFT NS 1.001–1.004 / 1.001–1.023, m = 5, 5, 6; WSLS/GTFT not evaluable | RR/REPORT_v3.md §3; RR/REPORT_v5.md §2 |
| BC-M3-balanced: G2-opp NS 1.000–1.002; G2-own passes only at m = 1 | RR/REPORT_v4.md §2; RR/REPORT_v5.md §2 |
| seeds 0–9 v7 exploratory ranges | RR/REPORT_v7.md §6 |

## Analytic illustration (Fig. 1)

Fig. 1 is computed from the rule definitions in `paper/figures/make_figures.py`: noise-free play, one forced error. No trained network is involved.

## Revision 1 additions [POST-HOC]

| number | source |
|---|---|
| Axelrod 4.14.0: 243 strategies, 155 deterministic evaluated, none within 5 differences, closest 38 (Random Hunter) | paper/posthoc/axelrod_catalogue.json |
| 155 deterministic / 88 stochastic (draft §4.4, §6) | same, `n_evaluated` / `n_skipped` |
| D\* all R\*-cooperate (42/42); agents defect on 100% of natural R\*-defect suffixes (23–27 per seed) | paper/posthoc/rstar_defect_check.json |
| Milinski: 23 groups of 7 subjects; "might demand too much working memory capacity" | abstract, PMC1088906 (abstract-level) |

## Revision 2 additions (accuracy fixes)

| number | source |
|---|---|
| R\* cooperates on all 42 D\* suffixes | paper/posthoc/rstar_defect_check.json `Dstar_where_Rstar_cooperates` (POST-HOC) |
| always-cooperate rule, natural-set agreement 0.862–0.913; ≥ 0.90 in 1/5 seeds (seed 13: 0.913) | same, `per_seed.*.allC_agree_nat` |
| 23–27 natural R\*-defect suffixes per seed; agents defect on all (1.000); mean P(C) 0.014–0.075 | same, `n_Rstar_defect_nat`, `agent_defects_on_Rstar_defect_nat`, `mean_PC_on_Rstar_defect_nat` |
| all 8 engineering settings passed health on seed 100; selected = highest H-a (2.7946); confirmed on seeds 101 (2.7921) and 102 (2.7905) | research-records/g0_protocol_2026-11-22/REPORT_v4.md §3; LOCK.txt v4.1 entry |
| abstract length 288 words | word count of draft.md abstract after revision 2 |

## Revision 3 additions (v8 results; Marr framing)

Path abbreviations as above. `RES` = `experiments/ipd-standing/results/`; `RUN` = `experiments/ipd-standing/runs/`.

### Computational level: Gate 0 [analytic] (§3.2, §4.1, Table 1, Supplementary S6.2)

| number | source |
|---|---|
| locked rule: Δ ≥ 0.10, V(CTFT) ≥ 2.0, coop vs CTFT ≥ 0.5; K ≤ 4 at 40% weight; A ≥ 0.05 | RR/GATE0_v8.md |
| 283 opponents = 16 memory-one + 256 standing q-strategies + 11 named; 65,536 memory-two policies (exhaustive); S = CTFT + 256 | RR/GATE0_v8.md; RR/REPORT_v8_gate0.md §3 |
| regression CTFT 2.44688, R\* 2.44277 | RR/REPORT_v8_gate0.md §2; RES/gate0_v8.json `regression` |
| max Δ: memory-one 0; q-strategies 0.147; named 0.0036 (CTFT); GRIM −0.107; Prudent Pavlov −0.236 | RR/REPORT_v8_gate0.md §3 |
| 156 cooperable opponents, max Δ 0.061 (q01100100) | RR/REPORT_v8_gate0.md §3 |
| 4 opponents with Δ ≥ 0.10: V(CTFT) 1.09–1.54, coop vs CTFT 0.05–0.26 | RR/REPORT_v8_gate0.md §3 table; RES/gate0_v8_analysis.json `top15` |
| 0 standing-favouring; A(P8) = 0; A on C2 = 0.0006; sensitivity all 0 | RR/REPORT_v8_gate0.md §4; RES/gate0_v8_analysis.json `A_P8`, `sensitivity` |
| Press & Dyson: "Longer memory will not give Y any advantage" (main text; Appendix A heading "Shortest-Memory Player Sets the Rules of the Game") | PMC3387070 (partly read; see CITATIONS_TODO) |

### Implementational level: v8-A / v8-A.1 (§3.4, §4.3, §4.4, Fig. 7, Table 3, S4.2–S4.3, S6.3)

| number | source |
|---|---|
| v8-A tool failure: SHORTGATE passed 3/3 on 10–12 suffixes; 6 teacher-dependent, 6 not | RR/REPORT_v8A_tool.md §3–4 |
| v8-A.1 tool: GATED breadth 0.814–0.849, NS 1.00; SHORTGATE breadth 0.025; R\*, SHIFT-4 0 cells; fidelity on analysed cells 0.969–1.000 (GATED), 0.994 (SHORTGATE) | RR/REPORT_v8A1_tool.md §3 |
| confirmatory seeds 10–14: analysed 198–205, usable 175–186, breadth 0.854–0.916 | RR/REPORT_v8A.md §1; RES/v8a1_confirmatory.json |
| H_A1 NS 1.000–1.003; random 0.007–0.028; orth −0.002…0.000; inv ≤ 0.001 | same |
| H_A2 NS 1.000–1.002; random 0.000–0.016; orth −0.003…0.000; inv ≤ 0.001 | same |
| NS by L = 1.00; at suffix step 1/2: 0.937–1.019; k-curve 1.00; probe 1.00 | RR/REPORT_v8A.md §1 descriptives |
| geometry: ≥ 98.6% along d; within 0.00–0.23; between 5.6–6.7 [post hoc] | RR/REPORT_v8A.md §1; RES/v8a1_confirmatory_geometry_posthoc.json |
| exploratory 0–9: 10/10; NS 0.999–1.002; breadth 0.818–0.925; random 0.017–0.037; orth −0.015…0.000; inv ≤ 0.008 | RR/REPORT_v8A.md §2; RES/v8a1_exploratory.json |
| probe 1.00 on BC-R\* and SHIFT-4 | RR/REPORT_v8A1_tool.md §4 |

### Implementational level: v8-A2 / v8-A2.1 (§3.4, §4.3, Fig. 8, S4.4, S6.4)

| number | source |
|---|---|
| v8-A2 tool failure: LATCH SWITCH 1/3 (f_mid 0.081–0.116); COUNTER INTERMEDIATE (f_mid 0.200–0.231) / GRADED (w 0.810–0.848); COUNTER 83/100 hostile at q = 0.5 | RR/REPORT_v8A2_tool.md §2–3 |
| v8-A2.1 tool: LATCH SW/SW (f_mid 0, w 0.004); COUNTER GR/SW (0.720, 0.004); COUNTER-SOFT GR/GR (0.720, ≥ 43.9); 3/3 each | RR/REPORT_v8A21_tool.md §2 |
| confirmatory: f_mid 0.709–0.904; ρ 0.918–1.000; median w 0.081–0.128 (IQR up to 0.194) | RR/REPORT_v8A2.md §1; RUN/v8a21_agents/agent_s1[0-4].json |
| mean s r = 0: 0.13–0.31; r = 1: 0.83–0.94; P(C) 0.00–0.14 at every r | same, `test1.mean_s_by_r`, `meanP_by_r` |
| projected f_mid 0.041–0.287 | same, `projected` |
| relaxation final s: CC −0.04…0.36; DD 0.79–1.05 (all 21 α) | same, `relaxation` (checked over all α in Revision 3) |
| exploratory: 10/10; f_mid 0.817–0.933; w 0.097–0.169; max P(C) 0.06–0.26; projected 0.021–0.307 | RR/REPORT_v8A2.md §2 |
| Fig. 8 right panel: suffix-averaged P(C) vs α per seed; red curve is an illustration (logistic with the median of the five seeds' median per-suffix widths, w = 0.11; centre 0.5, amplitude 0.05–0.88 chosen for display) | RUN/v8a21_agents/agent_s1[0-4].json `test2`; paper/figures/make_figures.py `fig8` |

### Counts

| number | source |
|---|---|
| 13 protocol files + 1 configuration-selection entry locked | RR/LOCK.txt |
| abstract 186 words; body (§1–§7 incl. tables) ≈ 4,570 words | word count of draft.md, Revision 3 |
| 10 pages | Microsoft Word `compute statistics` on ECTI-CIT_review_draft.docx (Revision 3) |

## Revision 4 additions [POST-HOC, reviewer-requested] unless stated otherwise

RP = `research-records/g0_protocol_2026-11-22/REPORT_posthoc_review.md`; PA–PD = `experiments/ipd-standing/results/posthoc_review_{A,B,C,D}.json`.

| number (draft / Supplementary location) | source |
|---|---|
| regression: CTFT 2.44688, R\* 2.44277 (S7) | RP "Regression check"; PA `regression` |
| best memory-two on C2 2.6459; best standing 2.5705 (q11000011); gap −0.0755 (§4.1, S7.2) | RP §A; PA `result.best_M2`, best over S |
| R\* rank 7,153 / 65,536; 0.2032 below best M2 (§4.1, S7.2) | RP §A table |
| CTFT rank 27 / 257 S; 0.1236 below best S (S7.2) | RP §A table |
| TFT-ATFT 2.4808, rank 3,373 (δ = 0.99); 2.5343, rank 3,150 (δ = 0.90) (§4.1, §5, S7.2) | RP §A/§D; PA `regression.TFTATFT` |
| δ = 0.90: best M2 2.6268; best S 2.5985; gap −0.0282; R\* 2.4592, rank 20,050; CTFT 2.5112 (§4.1, S7.2) | RP §A/§B; PB `pool_optimum` |
| δ = 0.90 per-opponent: cooperable n = 179, max Δ 0.068 (q10000001); Δ ≥ 0.10: 0; Δ ≥ 0.05: 5; standing-favouring 0; C2 sum 0.0005 (§4.1, §5, S7.3) | RP §B table |
| δ = 0.99 per-opponent comparison column (S7.3) | RP §B table (from gate0_v8.json) |
| MC: 120 cells × 20,000 episodes; coverage 0.917; 10 outside; max \|diff\| 0.057; max \|z\| 3.01 (§4.1, S7.4) | RP §C; PC `n_cells`, `ci95_coverage`, `n_outside_ci95`, `max_abs_diff`, `max_abs_z` |
| MC re-run: 10 cells × 200,000 episodes, fresh seeds, 0 outside, max \|diff\| 0.0064, max \|z\| 1.47 (§4.1, S7.4) | RP §C follow-up; PC `followup_outside_cells` |
| effective discount γ·δ = 0.891; objective formula (§3.1, S7.1) | RP "Exact objective used by Gate 0…" |
| TFT-ATFT vs R\*: 5/16 memory-two states, all TFT-ATFT = D; 106/340 suffixes; 26 in D\* (§4.2, S7.5) | RP §D; PD `n_m2_states_differ`, `n_suffixes_differ`, `n_differ_in_Dstar` |
| agents on disagreement set ∩ natural: R\* 0.978–1.000 ("0.98–1.00"), TFT-ATFT 0.000–0.022 ("0.00–0.02") (§4.2, S7.5) | PD `per_seed.*.RSTAR.diffset_nat`, `TFTATFT.diffset_nat` |
| TFT-ATFT natural-set agreement 0.637–0.668 ("0.64–0.67"), mean 0.648; all-340 mean 0.665 (Table 2, S7.5) | PD `per_seed.*.TFTATFT.nat`, `.all` (mean computed over the 5 seeds) |
| [exploratory, not post hoc] G2 on seeds 0–4: G2-opp NS 0.08–0.15; G2-own NS 0.21–0.46; orthogonal 0.45–0.91 (§4.2) | research-records/g0_protocol_2026-11-22/REPORT_v5.md §4 |
| [locked results, not post hoc] warm-up retention per seed and context, seeds 10–14: GTFT retained 61/62/69/66/61 (dropped 31–39%); WSLS 0/100; TFT, CTFT, ALLD 100/100 (S8.1) | experiments/ipd-standing/results/v7_confirmatory.json `per_seed.*.ctx.*.completed/drop_rate` |
| [locked] G0 warm-ups seeds 5–9: 1000/1000, median 13; TF2T 5.7% / 0% (S8.1) | experiments/ipd-standing/runs/pipeline_v5_confirmatory.json `G0_per_seed.*.warm` |
| [locked] natural set 281–289 (seeds 10–14) (S8.2) | PD `per_seed.*.n_nat` (copied from the locked battery files) |
| log-likelihood formula, ε_fit = 0.01, unweighted suffixes; natural-set criterion (S8.2) | research-records/g0_protocol_2026-11-22/PROTOCOL_v6.md §A, §D |
| abstract 193 words | word count of draft.md, Revision 4 |
