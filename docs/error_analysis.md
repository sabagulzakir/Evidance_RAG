# Error analysis: 10 real failure cases

Research prototype, not medical advice.

**How the cases were chosen.** All 11 wrong answers of system C were read, plus random samples of 4 questions that C withheld although B was right, and 4 questions where simple RAG (B) was wrong but the LLM alone (A) was right. Ten cases were then picked to show different causes. The choice is purposive, so the group sizes are **not** estimates of how often each cause occurs. Every statement about what a passage says was checked against the full passage text. The grouping is a first pass made with AI assistance and should be reviewed by the author.

`p1` and `p2` are the grader's P(Yes) after the first and second search; the threshold is 0.90. Passage text is not reproduced here because the corpus has no declared licence.

## E1. The evidence held the answer, but the model misread it (4)

| # | Question id | What happened |
|---|---|---|
| 1 | `mmlu::professional_medicine-007` | Gold: C, multinodular goitre. Passages say Graves' uptake is homogeneous and multinodular goitre shows multiple areas of raised and reduced uptake. The model still chose B, Graves' disease. p1 = 0.999. |
| 2 | `mmlu::college_biology-034` | Gold: D. A passage says the new DNA strand has the opposite direction. The model ignored strand direction and chose B. p1 = 0.940. |
| 3 | `mmlu::anatomy-116` | Gold: D, all three tissues. The model's own reason names two of the three, which rules out any single-tissue option, yet it chose C. (The passages do not use the word for the third tissue.) p1 = 1.000. |
| 4 | `medmcqa::415631ce-90ea-4872-a5cf-3fe2c83e3b4d` | Gold: D, norovirus. Round 1 was right. After the second search the model's reason says norovirus but its letter is A, calicivirus. p1 = 0.000, p2 = 1.000. Noroviruses are caliciviruses, so the options overlap and the label is debatable. |

## E2. On-topic evidence wrongly graded as sufficient (3)

| # | Question id | What happened |
|---|---|---|
| 5 | `medqa::0932` | Osteoarthritis; gold: D, no further work-up. The passages give no work-up guidance for osteoarthritis. The model chose C, MRI. p1 = 0.993. |
| 6 | `mmlu::professional_medicine-027` | Carrier risk in Duchenne dystrophy; gold: D, uncertain because of X inactivation. No passage mentions X inactivation. The model chose B and called a normal creatine kinase value raised. The LLM alone was right. p1 = 0.002, p2 = 0.924. |
| 7 | `medmcqa::040be818-df88-4fad-959a-96d3cc4ee9f1` | Streptococcal adhesion to teeth; gold: C, extracellular polysaccharides. Passages mention adherence and acid, not polysaccharides. The model chose B. The LLM alone was right. p1 = 1.000. |

## E3. A correct answer was withheld (2)

| # | Question id | What happened |
|---|---|---|
| 8 | `medqa::0142` | Vincristine neuropathy; gold: A, tubulin. Passages are on topic but never mention tubulin, so abstaining follows the rule. B was right, probably from the model's own knowledge. p1 = 0.777, p2 = 0.269. |
| 9 | `medqa::1096` | Earring contact dermatitis; gold: C, type IV hypersensitivity. The second search did find passages on nickel allergy and delayed hypersensitivity, but p2 was only 0.269. The grader was too strict. |

## E4. Off-topic retrieval overrode a correct answer (1)

| # | Question id | What happened |
|---|---|---|
| 10 | `medmcqa::8ad9acc0-4de3-4d82-86a4-7d8ccfdb8c68` | Periapical bone resorption; gold: C, both IL-1 and TNF. The first passages mention neither, and B answered "None" although the LLM alone was right. The second search found a passage naming both and the second answer was right, but p2 was 0.000, so C abstained. |

## What the cases suggest

1. Sufficiency grading cannot fix reading errors: in E1 the evidence was good enough and the answer step failed.
2. The grader seems to reward topic match more than the presence of the deciding fact (E2).
3. The grader also errs the other way: it rejected useful second-round evidence (cases 9 and 10).
4. A correct letter does not prove grounding. In case 9, B was right in round 1 while citing irrelevant passages.
