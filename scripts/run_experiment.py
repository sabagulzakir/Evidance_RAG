"""Runs the experiment on one split and writes a resumable trace.

  python scripts/run_experiment.py --split tune --work_dir /content/drive/MyDrive/EvidenceRAG
  python scripts/run_experiment.py --split test --work_dir ...
  python scripts/run_experiment.py --split tune --limit 10 ...    # smoke test

Then selects tau on the tuning trace (select_tau.py) BEFORE the test split is run."""
import argparse
import json
import os
import platform
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from erag.config import RunConfig  # noqa: E402
from erag.data import get_items, load_benchmark, load_corpus  # noqa: E402
from erag.pipeline import run_split  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["tune", "test"], required=True)
    ap.add_argument("--work_dir", required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--llm_name", default=None, help="override (CPU smoke test only)")
    ap.add_argument("--no_4bit", action="store_true", help="CPU smoke test only")
    ap.add_argument("--corpus_limit", type=int, default=0, help="CPU smoke test only")
    ap.add_argument("--out_name", default=None)
    args = ap.parse_args()

    import torch
    cfg = RunConfig()
    if args.llm_name:
        cfg.llm_name = args.llm_name
    if args.no_4bit:
        cfg.load_in_4bit = False
    cfg.corpus_limit = args.corpus_limit
    device = "cuda" if torch.cuda.is_available() else "cpu"

    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
    W = args.work_dir
    res_dir = os.path.join(W, "results")
    os.makedirs(res_dir, exist_ok=True)

    if args.split == "test" and not os.path.exists(os.path.join(res_dir, "tau.json")):
        sys.exit("tau.json missing: run the tuning split and select_tau.py first.")

    bench = load_benchmark(os.path.join(W, "data", "benchmark.json"))
    with open(os.path.join(root, "data", "splits.json"), encoding="utf-8") as f:
        splits = json.load(f)
    items = get_items(bench, splits[args.split])

    t0 = time.time()
    corpus = load_corpus(os.path.join(W, "data", "textbooks.parquet"), cfg.corpus_limit)
    from erag.retrieval import HybridRetriever
    retriever = HybridRetriever(corpus, cfg, os.path.join(W, "index"), device=device)
    print(f"retriever ready ({len(corpus)} passages) in {time.time() - t0:.0f}s")

    from erag.llm import LLM
    t0 = time.time()
    llm = LLM(cfg, device=device)
    print(f"LLM ready in {time.time() - t0:.0f}s")

    info = {"config": cfg.to_dict(), "device": device, "python": platform.python_version(),
            "torch": torch.__version__,
            "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None}
    for mod in ("transformers", "bitsandbytes", "bm25s", "faiss", "sentence_transformers"):
        try:
            info[mod] = __import__(mod).__version__
        except Exception:  # noqa: BLE001
            info[mod] = None
    with open(os.path.join(res_dir, f"run_info_{args.split}.json"), "w") as f:
        json.dump(info, f, indent=1)

    out = os.path.join(res_dir, args.out_name or f"{args.split}_trace.jsonl")
    run_split(items, llm, retriever, cfg, out, limit=args.limit)


if __name__ == "__main__":
    main()
