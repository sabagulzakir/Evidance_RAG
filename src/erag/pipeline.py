"""Runs every component for one question and saves a full trace (one JSON line per question).

For each question we compute ALL components once:
  closed-book answer (A); retrieval round 1; grade round 1; answer round 1 (= B);
  query rewrite; retrieval round 2; grade round 2; answer round 2.
Systems A-D are then deterministic functions of this trace (see analysis.apply_policies).
Computing a component that a system would skip never changes that system's output, and each
system's time is the sum of ONLY the components it actually uses. Greedy decoding means the
answer for identical inputs is identical, so B's round-1 answer is the same call C and D make."""
import json
import os
import time

from . import prompts
from .llm import parse_answer, parse_citations


def _timed(fn, *a, **kw):
    t0 = time.perf_counter()
    out = fn(*a, **kw)
    return out, time.perf_counter() - t0


def run_question(item, llm, retriever, cfg):
    q, opts = item["question"], item["options"]
    letters = set(opts.keys())
    S = prompts.SYSTEM
    rec = {k: item[k] for k in ("uid", "dataset", "qid", "answer")}
    t = {}

    (a_txt, a_len), t["A_answer"] = _timed(llm.generate, S, prompts.closed_book(q, opts),
                                           cfg.max_new_tokens_answer)
    rec["A"] = {"raw": a_txt, "pred": parse_answer(a_txt, letters), "prompt_tokens": a_len}

    # Round 1: question-only retrieval
    def retrieve(query):
        lists = retriever.ranked_lists(query)
        return lists, retriever.fuse(lists, cfg.k)
    (lists1, docs1), t["retrieve1"] = _timed(retrieve, q)
    pass1 = retriever.passages(docs1)
    p1, t["grade1"] = _timed(llm.p_yes, S, prompts.grade(q, opts, pass1))
    (b_txt, b_len), t["answer1"] = _timed(llm.generate, S, prompts.with_evidence(q, opts, pass1),
                                          cfg.max_new_tokens_answer)
    rec["round1"] = {"query": q, "doc_ids": [p["id"] for p in pass1], "p_sufficient": p1,
                     "raw": b_txt, "pred": parse_answer(b_txt, letters),
                     "citations": parse_citations(b_txt), "prompt_tokens": b_len}

    # Round 2: rewrite (question only), retrieve again, fuse with round-1 lists
    (rw, _), t["rewrite"] = _timed(llm.generate, S, prompts.rewrite(q), cfg.max_new_tokens_rewrite)
    rw = rw.splitlines()[0].strip().strip('"') if rw.strip() else q

    def retrieve2(query):
        lists2 = retriever.ranked_lists(query)
        return retriever.fuse(lists1 + lists2, cfg.k)
    docs2, t["retrieve2"] = _timed(retrieve2, rw)
    pass2 = retriever.passages(docs2)
    p2, t["grade2"] = _timed(llm.p_yes, S, prompts.grade(q, opts, pass2))
    (c_txt, c_len), t["answer2"] = _timed(llm.generate, S, prompts.with_evidence(q, opts, pass2),
                                          cfg.max_new_tokens_answer)
    rec["round2"] = {"query": rw, "doc_ids": [p["id"] for p in pass2], "p_sufficient": p2,
                     "raw": c_txt, "pred": parse_answer(c_txt, letters),
                     "citations": parse_citations(c_txt), "prompt_tokens": c_len}
    rec["time_s"] = t
    return rec


def done_uids(path):
    if not os.path.exists(path):
        return set()
    out = set()
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    out.add(json.loads(line)["uid"])
                except json.JSONDecodeError:
                    pass  # a half-written last line from a disconnect is ignored and redone
    return out


def repair_trace(path):
    """Drops a half-written line left by a disconnect, so the next record starts cleanly."""
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8", errors="replace") as f:
        lines = [l.strip() for l in f if l.strip()]
    good = []
    for l in lines:
        try:
            json.loads(l)
            good.append(l)
        except json.JSONDecodeError:
            print("dropping one incomplete record (it will be re-run)")
    if len(good) != len(lines) or not open(path, "rb").read().endswith(b"\n"):
        with open(path + ".tmp", "w", encoding="utf-8") as f:
            f.write("".join(l + "\n" for l in good))
        os.replace(path + ".tmp", path)


def run_split(items, llm, retriever, cfg, out_path, limit=None, log_every=1):
    """Appends one line per finished question and fsyncs, so a disconnect loses at most the
    question in progress. Re-running skips finished questions."""
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    repair_trace(out_path)
    finished = done_uids(out_path)
    if limit is not None:          # e.g. limit=10 -> only the first 10 questions of the split
        items = items[:limit]
    todo = [it for it in items if it["uid"] not in finished]
    print(f"{len(finished)} done, {len(todo)} to run -> {out_path}")
    for n, it in enumerate(todo, 1):
        rec = run_question(it, llm, retriever, cfg)
        with open(out_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        if n % log_every == 0:
            tot = sum(rec["time_s"].values())
            print(f"[{n}/{len(todo)}] {rec['uid']} gold={rec['answer']} "
                  f"A={rec['A']['pred']} B={rec['round1']['pred']} p1={rec['round1']['p_sufficient']:.2f} "
                  f"p2={rec['round2']['p_sufficient']:.2f} ({tot:.1f}s)", flush=True)
