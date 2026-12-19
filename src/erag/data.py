"""Benchmark loading, split creation and corpus loading."""
import hashlib
import json
import os
import urllib.request

import numpy as np

from .config import (CORPUS_URL, DATASETS, MIRAGE_SHA256, MIRAGE_URL, SEED,
                     TEST_PER_DATASET, TUNE_PER_DATASET)


def _download(url, path):
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        tmp = path + ".part"
        urllib.request.urlretrieve(url, tmp)
        os.replace(tmp, path)
    return path


def load_benchmark(path):
    _download(MIRAGE_URL, path)
    with open(path, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    if digest != MIRAGE_SHA256:
        raise ValueError(f"benchmark.json hash mismatch: {digest}")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def make_splits(benchmark):
    """Fixed-seed split: for each dataset, permute sorted ids; first 100 -> test,
    the next n -> tuning. Test and tuning never overlap."""
    splits = {"seed": SEED, "test": [], "tune": []}
    for i, name in enumerate(DATASETS):
        ids = sorted(benchmark[name].keys())
        rng = np.random.default_rng(SEED + i)
        perm = [ids[j] for j in rng.permutation(len(ids))]
        n_tune = TUNE_PER_DATASET[name]
        splits["test"] += [{"dataset": name, "qid": q} for q in perm[:TEST_PER_DATASET]]
        splits["tune"] += [{"dataset": name, "qid": q}
                           for q in perm[TEST_PER_DATASET:TEST_PER_DATASET + n_tune]]
    test_keys = {(x["dataset"], x["qid"]) for x in splits["test"]}
    assert not test_keys & {(x["dataset"], x["qid"]) for x in splits["tune"]}
    return splits


def get_items(benchmark, split_entries):
    items = []
    for e in split_entries:
        q = benchmark[e["dataset"]][e["qid"]]
        items.append({"uid": f'{e["dataset"]}::{e["qid"]}', "dataset": e["dataset"],
                      "qid": e["qid"], "question": q["question"],
                      "options": q["options"], "answer": q["answer"]})
    return items


def load_corpus(path, limit=0):
    import pandas as pd
    _download(CORPUS_URL, path)
    df = pd.read_parquet(path, columns=["id", "title", "content", "contents"])
    if limit:
        df = df.iloc[:limit]
    return df.reset_index(drop=True)
