"""Selects the sufficiency threshold tau on the 50 tuning questions only, then locks it.
Refuses to overwrite an existing tau.json, so tau cannot be changed after seeing test results."""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from erag.analysis import load_trace, select_tau, tau_grid  # noqa: E402
from erag.config import RunConfig  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--work_dir", required=True)
args = ap.parse_args()

res = os.path.join(args.work_dir, "results")
out = os.path.join(res, "tau.json")
if os.path.exists(out):
    with open(out) as f:
        print(f"tau already selected and locked: {json.load(f)['tau']} (kept unchanged)")
    sys.exit(0)
trace = load_trace(os.path.join(res, "tune_trace.jsonl"))
if len(trace) != 50:
    sys.exit(f"tuning trace has {len(trace)} questions; expected 50. Finish the tuning run first.")
if os.path.exists(os.path.join(res, "test_trace.jsonl")):
    sys.exit("test_trace.jsonl already exists: tau must be chosen before any test question is run.")
tau, table = select_tau(trace, tau_grid(RunConfig()))
with open(out, "w") as f:
    json.dump({"tau": tau, "rule": "argmax over grid of (#correct - #wrong)/N for system C on "
               "the tuning set; ties -> smallest tau", "n_tune": len(trace), "grid": table}, f, indent=1)
print(f"selected tau = {tau}")
for r in table:
    print(f"tau={r['tau']:.2f} score={r['score']:+.3f} cov={r['coverage']:.2f} "
          f"acc_ans={r['accuracy_answered']:.3f}")
