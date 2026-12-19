"""Shows what systems A-D did on one test question, from the saved results (no GPU needed).

  python scripts/show_case.py medqa::1096        # one question
  python scripts/show_case.py --list             # ids where C and B differ
"""
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.stdout.reconfigure(encoding="utf-8")
from erag.analysis import apply_policies, load_trace  # noqa: E402

tau = json.load(open(os.path.join(ROOT, "results", "tau.json"), encoding="utf-8"))["tau"]
trace = load_trace(os.path.join(ROOT, "results", "test_trace.jsonl"))
trace = list(trace.values()) if isinstance(trace, dict) else trace
options = {}
path = os.path.join(ROOT, "data_raw", "benchmark.json")
if os.path.exists(path):
    options = json.load(open(path, encoding="utf-8"))


def letter(out):
    return out.get("pred") or "INSUFFICIENT EVIDENCE"


arg = sys.argv[1] if len(sys.argv) > 1 else "medqa::1096"
if arg == "--list":
    for rec in trace:
        o = apply_policies(rec, tau)
        if letter(o["B"]) != letter(o["C"]) and o["C"].get("pred"):
            print(f"{rec['uid']:60} gold {rec['answer']}  B {letter(o['B'])}  C {letter(o['C'])}")
    sys.exit()

rec = next((r for r in trace if r["uid"].startswith(arg)), None)
if rec is None:
    sys.exit(f"No test question with id {arg}")
out = apply_policies(rec, tau)
print(f"\nResearch prototype, not medical advice.\n\nQuestion {rec['uid']}\n{rec['round1']['query']}\n")
ds, qid = rec["uid"].split("::")
for k, v in options.get(ds, {}).get(qid, {}).get("options", {}).items():
    print(f"  {k}. {v}")
print(f"\nCorrect answer: {rec['answer']}\n")
for n in (1, 2):
    r = rec[f"round{n}"]
    verdict = "sufficient" if r["p_sufficient"] >= tau else "NOT sufficient"
    if n == 2:
        if rec["round1"]["p_sufficient"] >= tau:
            break
        print(f"  rewritten query: {r['query']}")
    print(f"Search {n}: P(Yes) = {r['p_sufficient']:.3f}, threshold {tau:.2f} -> {verdict}")
    print("  passages: " + ", ".join(r["doc_ids"]))
print()
names = {"A": "LLM only", "B": "Simple RAG", "C": "Evidence-checked RAG", "D": "C without re-search"}
for s in "ABCD":
    p = letter(out[s])
    mark = "abstained" if not out[s].get("pred") else "correct" if p == rec["answer"] else "wrong"
    print(f"{s}  {names[s]:22} {p:24} {mark}")
