# Main results (test set, N = 300, tau = 0.9)

| System | Accuracy (all) | Coverage | Accuracy (answered) | Wrong-answer rate | Abstention rate | Time / question (s) | Unparsed |
|---|---|---|---|---|---|---|---|
| A. LLM only | 64.3 [59.0, 69.7] | 100.0 [100.0, 100.0] | 64.3 [59.0, 69.7] | 35.7 [30.3, 41.0] | 0.0 [0.0, 0.0] | 2.23 [2.14, 2.33] | 1 |
| B. Simple RAG | 60.3 [54.7, 66.0] | 100.0 [100.0, 100.0] | 60.3 [54.7, 66.0] | 39.7 [34.0, 45.3] | 0.0 [0.0, 0.0] | 4.70 [4.58, 4.83] | 1 |
| C. Evidence-checked RAG | 21.7 [17.0, 26.3] | 25.3 [20.3, 30.3] | 85.5 [77.1, 93.1] | 3.7 [1.7, 6.0] | 74.7 [69.7, 79.7] | 5.35 [5.15, 5.57] | 0 |
| D. C without re-search | 15.0 [11.0, 19.3] | 16.7 [12.7, 21.0] | 90.0 [81.0, 97.8] | 1.7 [0.3, 3.3] | 83.3 [79.0, 87.3] | 2.55 [2.36, 2.75] | 0 |

Percentages with 95% bootstrap CIs (10,000 resamples). Abstentions count as not correct.

# Paired tests (exact McNemar, Holm-corrected)

| Comparison | Metric | Difference (pp) | 95% CI (pp) | Only 1st | Only 2nd | p | p (Holm) |
|---|---|---|---|---|---|---|---|
| B vs A | correct rate | -4.0 | [-9.0, +1.0] | 25 | 37 | 0.1619 | 0.1619 |
| C vs B | correct rate | -38.7 | [-44.7, -32.7] | 5 | 121 | 0.0000 | 0.0000 |
| C vs B | wrong rate | -36.0 | [-41.7, -30.3] | 3 | 111 | 0.0000 | 0.0000 |
| D vs B | correct rate | -45.3 | [-51.0, -39.7] | 0 | 136 | 0.0000 | 0.0000 |
| D vs B | wrong rate | -38.0 | [-43.7, -32.7] | 0 | 114 | 0.0000 | 0.0000 |
| C vs D | correct rate | +6.7 | [+4.0, +9.7] | 20 | 0 | 0.0000 | 0.0000 |
| C vs D | wrong rate | +2.0 | [+0.7, +3.7] | 6 | 0 | 0.0312 | 0.0625 |

# Per dataset (accuracy over all / wrong-answer rate / coverage, %)

| Dataset | n | A | B | C | D |
|---|---|---|---|---|---|
| medmcqa | 100 | 60.0 / 40.0 / 100.0 | 54.0 / 46.0 / 100.0 | 11.0 / 3.0 / 14.0 | 9.0 / 1.0 / 10.0 |
| medqa | 100 | 61.0 / 39.0 / 100.0 | 57.0 / 43.0 / 100.0 | 25.0 / 3.0 / 28.0 | 11.0 / 1.0 / 12.0 |
| mmlu | 100 | 72.0 / 28.0 / 100.0 | 70.0 / 30.0 / 100.0 | 29.0 / 5.0 / 34.0 | 25.0 / 3.0 / 28.0 |
