"""Creates data/splits.json (fixed seed). Run once; the file is committed and then locked."""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from erag.data import load_benchmark, make_splits

root = os.path.join(os.path.dirname(__file__), "..")
bench = load_benchmark(os.path.join(root, "data_raw", "benchmark.json"))
splits = make_splits(bench)
with open(os.path.join(root, "data", "splits.json"), "w", encoding="utf-8") as f:
    json.dump(splits, f, indent=1)
from collections import Counter
print({k: Counter(x["dataset"] for x in splits[k]) for k in ("test", "tune")})
