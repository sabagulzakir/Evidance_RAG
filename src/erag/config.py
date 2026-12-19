"""Central configuration. Every experiment setting lives here so runs are reproducible."""
from dataclasses import dataclass, asdict

# MIRAGE benchmark pinned to an exact commit, with its SHA-256 checked after download.
MIRAGE_COMMIT = "392943af99cd94cafd50a0de2e7fca24bbf65494"
MIRAGE_URL = f"https://raw.githubusercontent.com/gzxiong/MIRAGE/{MIRAGE_COMMIT}/benchmark.json"
MIRAGE_SHA256 = "6f7f08c64cd2efe02a5d0c247229813c90db345d9dd6e3a451b5d24146d0f8fa"

# MedRAG Textbooks corpus (125,847 snippets) via the Hugging Face parquet export.
CORPUS_URL = ("https://huggingface.co/datasets/MedRAG/textbooks/resolve/"
              "refs%2Fconvert%2Fparquet/default/train/0000.parquet")

SEED = 42
DATASETS = ("medqa", "medmcqa", "mmlu")        # MIRAGE keys
TEST_PER_DATASET = 100                          # 300 test questions
TUNE_PER_DATASET = {"medqa": 17, "medmcqa": 17, "mmlu": 16}  # 50 tuning questions


@dataclass
class RunConfig:
    llm_name: str = "Qwen/Qwen2.5-7B-Instruct"
    load_in_4bit: bool = True                   # NF4 via bitsandbytes (fits a free T4)
    embed_name: str = "BAAI/bge-small-en-v1.5"
    bge_query_prefix: str = "Represent this sentence for searching relevant passages: "
    k: int = 5                                  # passages given to the LLM
    candidates_per_retriever: int = 50          # depth fed into reciprocal rank fusion
    rrf_k: int = 60                             # standard RRF constant
    max_new_tokens_answer: int = 80
    max_new_tokens_rewrite: int = 40
    corpus_limit: int = 0                       # 0 = full corpus; >0 only for CPU smoke tests
    tau_grid_start: float = 0.05
    tau_grid_stop: float = 0.95
    tau_grid_step: float = 0.05

    def to_dict(self):
        return asdict(self)
