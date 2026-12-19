# Evidence-Checked RAG for Reducing Hallucination in Medical Question Answering

> **Research prototype, not medical advice.** Do not use the outputs for diagnosis or treatment.

**[Open the demo page](https://sabagulzakir.github.io/Evidance_RAG/)** to browse all 300 test questions (saved results, not a live model).

Does it help if a RAG system checks its evidence before it answers? This project compares four question-answering systems on 300 medical exam questions, using one small open model.

| ID | System | What it does |
|----|--------|--------------|
| A | LLM only | Answers from the model's own knowledge |
| B | Simple RAG | Retrieves five textbook passages, then answers with citations |
| C | Evidence-checked RAG | Grades whether the passages are sufficient. If not, rewrites the query and searches once more. Then answers with citations or says "insufficient evidence" |
| D | Ablation | C without the second search |

Grading retrieved evidence is **not a new idea**: see CRAG (Yan et al., 2024) and Self-RAG (Asai et al., 2023). This project contributes a controlled comparison, an ablation and an error analysis.

![architecture](docs/fig_architecture.png)

## Results

300 test questions, threshold 0.90 chosen on 50 separate tuning questions. Values are % with 95% bootstrap confidence intervals.

| System | Accuracy, all | Coverage | Accuracy, answered | Wrong answers | Time (s) |
|---|---|---|---|---|---|
| A LLM only | 64.3 (59.0–69.7) | 100 | 64.3 (59.0–69.7) | 35.7 (30.3–41.0) | 2.23 |
| B Simple RAG | 60.3 (54.7–66.0) | 100 | 60.3 (54.7–66.0) | 39.7 (34.0–45.3) | 4.70 |
| C Evidence-checked | 21.7 (17.0–26.3) | 25.3 (20.3–30.3) | 85.5 (77.1–93.1) | 3.7 (1.7–6.0) | 5.35 |
| D C without re-search | 15.0 (11.0–19.3) | 16.7 (12.7–21.0) | 90.0 (81.0–97.8) | 1.7 (0.3–3.3) | 2.55 |

- **Evidence checking cut wrong answers** from 39.7% to 3.7%, but three in four questions went unanswered.
- **The gain comes mainly from choosing when to answer.** On the 76 questions C answered, C was right 65 times and simple RAG 63 times.
- **Simple RAG did not beat the model alone** (−4.0 points, not significant).
- **The second search** raised coverage from 16.7% to 25.3% and roughly doubled the time per question.

Full tables are in `analysis_outputs/tables.md`. Ten failure cases are explained in `docs/error_analysis.md`.

## Look at one question (no GPU needed)

```bash
python scripts/show_case.py medqa::0455                   # A and B wrong, C right after re-search
python scripts/show_case.py medqa::1096                   # C abstains although B is right
python scripts/show_case.py mmlu::professional_medicine-007   # all systems wrong
```

This reads the saved results. Answer options are shown only if `data_raw/benchmark.json` is present.

## Setup

| Component | Choice | Licence |
|-----------|--------|---------|
| Questions | [MIRAGE](https://github.com/Teddy-XiongGZ/MIRAGE), commit `392943a`, SHA-256 checked. 100 MedQA, 100 MedMCQA and 100 MMLU medical test questions, plus 50 for tuning. Seed 42, ids in `data/splits.json` | NCBI public domain; source datasets MIT |
| Corpus | [MedRAG/textbooks](https://huggingface.co/datasets/MedRAG/textbooks), 125,847 snippets | **No licence declared.** Used for non-commercial research only and **not included here** |
| Retrieval | BM25 (`bm25s`) and `BAAI/bge-small-en-v1.5` with FAISS, merged by reciprocal rank fusion, top 5. The query is the question only, never the answer options | MIT |
| Model | `Qwen/Qwen2.5-7B-Instruct`, 4-bit NF4, greedy decoding, Colab T4 | Apache-2.0 |

## Reproduce

**Analysis only (CPU).** The raw outputs are in `results/`.

```bash
pip install -r requirements.txt
mkdir data_raw
curl -L -o data_raw/benchmark.json https://raw.githubusercontent.com/gzxiong/MIRAGE/392943af99cd94cafd50a0de2e7fca24bbf65494/benchmark.json
curl -L -o data_raw/textbooks.parquet "https://huggingface.co/datasets/MedRAG/textbooks/resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet"
python scripts/analyze_results.py --results_dir results --out_dir analysis_outputs --benchmark data_raw/benchmark.json --corpus data_raw/textbooks.parquet
python scripts/extra_analysis.py
```

**Full run (GPU).** Open `notebooks/EvidenceRAG.ipynb` in Google Colab, choose a T4 GPU and run the cells in order. Progress is saved to Google Drive after every question. After a disconnect, run the notebook again and finished questions are skipped.

The reported results were produced on a Colab T4 by the same code, started from a PC with `scripts/run_on_colab.py` (needs `pip install google-colab-cli`). Package versions are in `results/run_info_test.json`.

## Layout

```
src/erag/          config, data, retrieval, prompts, model, pipeline, analysis
scripts/           experiment, threshold selection, analysis and demo scripts
notebooks/         self-contained Colab notebook
data/splits.json   fixed test and tuning question ids
results/           raw output, one JSON line per question
analysis_outputs/  tables and figures
docs/              architecture figure, error analysis, references
index.html         demo page; data.js is built by scripts/build_site.py
```

## Notes

- An abstention counts as not correct. The wrong-answer rate is over all questions.
- Tests are exact McNemar with Holm correction. Bootstrap uses 10,000 resamples.
- Each system's time is the sum of the components it uses, not end-to-end latency.
- An AI assistant (Claude Code) helped to write the code and analysis.
