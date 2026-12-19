"""Supplementary checks computed from the saved traces (written to extra.json):
grader quality, a matched-coverage random-abstention baseline, and re-search effects."""
import json, os, sys
import numpy as np
from scipy.stats import rankdata
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
from erag.analysis import load_trace, outcomes  # noqa: E402

T = load_trace(os.path.join(ROOT, "results", "test_trace.jsonl"))
tau = json.load(open(os.path.join(ROOT, "results", "tau.json")))["tau"]
O = outcomes(T, tau)
n = len(T)
ok = lambda r, k: (r[k]["pred"] == r["answer"])


def auroc(score, y):
    r, y = rankdata(score), np.asarray(y, bool)
    return float((r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


p1 = np.array([r["round1"]["p_sufficient"] for r in T])
p2 = np.array([r["round2"]["p_sufficient"] for r in T])
b1 = np.array([ok(r, "round1") for r in T])
b2 = np.array([ok(r, "round2") for r in T])
a = np.array([ok(r, "A") for r in T])
rng = np.random.default_rng(42)
res = {"tau": tau, "grader_auroc_round1": auroc(p1, b1), "grader_auroc_round2": auroc(p2, b2),
       "grader_auroc_round1_vs_closed_book_correct": auroc(p1, a)}
boot = [auroc(p1[i], b1[i]) for i in rng.integers(0, n, (2000, n))]
res["grader_auroc_round1_ci95"] = [float(x) for x in np.percentile(boot, [2.5, 97.5])]
for s in "CD":
    ans = np.array([o[s]["status"] != "abstain" for o in O])
    k = int(ans.sum())
    wrong = int(sum(o[s]["status"] == "wrong" for o in O))
    sims = np.array([(~b1[rng.choice(n, k, replace=False)]).sum() for _ in range(20000)])
    res[s] = {"answered": k, "correct": k - wrong, "wrong": wrong,
              "A_correct_on_same": int(a[ans].sum()), "B_correct_on_same": int(b1[ans].sum()),
              "A_acc_on_abstained": float(a[~ans].mean()), "B_acc_on_abstained": float(b1[~ans].mean()),
              "B_correct_but_abstained": int(b1[~ans].sum()),
              "random_abstention_wrong_rate": float(sims.mean() / n),
              "p_random_le_observed": float((sims <= wrong).mean())}
need2 = p1 < tau
res["re_search"] = {"triggered": int(need2.sum()), "then_answered": int((need2 & (p2 >= tau)).sum()),
                    "then_correct": int((need2 & (p2 >= tau) & b2).sum()),
                    "median_p1": float(np.median(p1)), "share_p1_below_0.05": float((p1 < .05).mean())}
res["retrieval_vs_closed_book"] = {"A_right_B_wrong": int((a & ~b1).sum()), "A_wrong_B_right": int((~a & b1).sum())}
json.dump(res, open(os.path.join(ROOT, "analysis_outputs", "extra.json"), "w"), indent=1)
print(json.dumps(res, indent=1))
