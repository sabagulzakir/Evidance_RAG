"""Turns saved traces into system outputs, metrics, CIs and paired tests.
Nothing here calls a model: every number is computed from the saved trace files."""
import json

import numpy as np

SYSTEMS = ("A", "B", "C", "D")
NAMES = {"A": "LLM only", "B": "Simple RAG", "C": "Evidence-checked RAG",
         "D": "C without re-search"}


def load_trace(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def _out(rec, pred, raw, time_s, round_used=None, citations=None):
    if pred is None and raw is None:
        status = "abstain"
    elif pred is not None and pred == rec["answer"]:
        status = "correct"
    else:
        status = "wrong"            # includes unparseable answers (pred None, raw text present)
    return {"status": status, "pred": pred, "invalid": raw is not None and pred is None,
            "time_s": time_s, "round": round_used, "citations": citations or [], "raw": raw}


def apply_policies(rec, tau):
    t = rec["time_s"]
    r1, r2 = rec["round1"], rec["round2"]
    out = {"A": _out(rec, rec["A"]["pred"], rec["A"]["raw"], t["A_answer"])}
    out["B"] = _out(rec, r1["pred"], r1["raw"], t["retrieve1"] + t["answer1"], 1, r1["citations"])
    base = t["retrieve1"] + t["grade1"]
    if r1["p_sufficient"] >= tau:
        d = _out(rec, r1["pred"], r1["raw"], base + t["answer1"], 1, r1["citations"])
        out["D"] = d
        out["C"] = dict(d)
    else:
        out["D"] = _out(rec, None, None, base)
        base2 = base + t["rewrite"] + t["retrieve2"] + t["grade2"]
        if r2["p_sufficient"] >= tau:
            out["C"] = _out(rec, r2["pred"], r2["raw"], base2 + t["answer2"], 2, r2["citations"])
        else:
            out["C"] = _out(rec, None, None, base2)
    return out


def outcomes(trace, tau):
    return [apply_policies(r, tau) for r in trace]


def _arrays(outs, s):
    st = np.array([o[s]["status"] for o in outs])
    return {"correct": (st == "correct").astype(float), "wrong": (st == "wrong").astype(float),
            "abstain": (st == "abstain").astype(float),
            "time": np.array([o[s]["time_s"] for o in outs], dtype=float)}


def _metrics(a, idx=None):
    if idx is not None:
        a = {k: v[idx] for k, v in a.items()}
    n = len(a["correct"])
    answered = n - a["abstain"].sum()
    return {"accuracy_all": a["correct"].mean(), "coverage": answered / n,
            "accuracy_answered": a["correct"].sum() / answered if answered else np.nan,
            "wrong_rate": a["wrong"].mean(), "abstention_rate": a["abstain"].mean(),
            "time_per_q_s": a["time"].mean()}


def metrics_with_ci(outs, n_boot=10000, seed=42):
    rng = np.random.default_rng(seed)
    n = len(outs)
    boots = rng.integers(0, n, size=(n_boot, n))
    res = {}
    for s in SYSTEMS:
        a = _arrays(outs, s)
        point = _metrics(a)
        samples = {k: [] for k in point}
        for idx in boots:
            for k, v in _metrics(a, idx).items():
                samples[k].append(v)
        res[s] = {k: {"value": float(point[k]),
                      "ci95": [float(np.nanpercentile(samples[k], 2.5)),
                               float(np.nanpercentile(samples[k], 97.5))]} for k in point}
        res[s]["n"] = n
        res[s]["n_invalid"] = int(sum(o[s]["invalid"] for o in outs))
    return res


def mcnemar_exact(x, y):
    """Exact McNemar test on paired binary outcomes x, y (two-sided binomial on discordant pairs)."""
    from scipy.stats import binomtest
    b = int(((x == 1) & (y == 0)).sum())
    c = int(((x == 0) & (y == 1)).sum())
    p = 1.0 if b + c == 0 else binomtest(b, b + c, 0.5).pvalue
    return b, c, float(p)


COMPARISONS = [("B", "A", "correct"), ("C", "B", "correct"), ("C", "B", "wrong"),
               ("D", "B", "correct"), ("D", "B", "wrong"), ("C", "D", "correct"),
               ("C", "D", "wrong")]


def paired_tests(outs, n_boot=10000, seed=42):
    rng = np.random.default_rng(seed)
    n = len(outs)
    boots = rng.integers(0, n, size=(n_boot, n))
    rows = []
    for s1, s2, metric in COMPARISONS:
        x, y = _arrays(outs, s1)[metric], _arrays(outs, s2)[metric]
        b, c, p = mcnemar_exact(x, y)
        diffs = (x[boots].mean(1) - y[boots].mean(1))
        rows.append({"comparison": f"{s1} vs {s2}", "metric": f"{metric} rate",
                     "diff": float(x.mean() - y.mean()),
                     "diff_ci95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
                     "only_first": b, "only_second": c, "p_mcnemar": p})
    # Holm-Bonferroni across the family of tests
    order = np.argsort([r["p_mcnemar"] for r in rows])
    m, running = len(rows), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * rows[i]["p_mcnemar"]))
        rows[i]["p_holm"] = running
    return rows


def tau_grid(cfg):
    return [round(x, 2) for x in np.arange(cfg.tau_grid_start, cfg.tau_grid_stop + 1e-9,
                                           cfg.tau_grid_step)]


def select_tau(tune_trace, grid):
    """Pre-registered rule: on the tuning set only, pick tau maximising
    (#correct - #wrong)/N for system C; ties -> smallest tau (more coverage)."""
    table = []
    for tau in grid:
        outs = outcomes(tune_trace, tau)
        m = _metrics(_arrays(outs, "C"))
        score = m["accuracy_all"] - m["wrong_rate"]
        table.append({"tau": tau, "score": float(score),
                      **{k: float(v) for k, v in m.items()}})
    best = max(table, key=lambda r: (round(r["score"], 10), -r["tau"]))
    return best["tau"], table


def per_dataset(outs, trace):
    res = {}
    for ds in sorted({r["dataset"] for r in trace}):
        sub = [o for o, r in zip(outs, trace) if r["dataset"] == ds]
        res[ds] = {s: {k: float(v) for k, v in _metrics(_arrays(sub, s)).items()} for s in SYSTEMS}
        res[ds]["n"] = len(sub)
    return res


def sweep(trace, grid):
    """Post-hoc coverage/risk sweep on the test set (descriptive only; tau was fixed on tuning)."""
    rows = []
    for tau in grid:
        outs = outcomes(trace, tau)
        for s in ("C", "D"):
            m = _metrics(_arrays(outs, s))
            rows.append({"tau": tau, "system": s, **{k: float(v) for k, v in m.items()}})
    return rows
