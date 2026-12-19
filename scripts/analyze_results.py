"""Phase 3: tables, charts, blinded hallucination sheet and failure-case export.
Reads ONLY the saved result files (results/test_trace.jsonl, results/tau.json).

  python scripts/analyze_results.py --results_dir results --out_dir analysis_outputs
"""
import argparse
import json
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from erag.analysis import (NAMES, SYSTEMS, load_trace, metrics_with_ci, outcomes,  # noqa: E402
                           paired_tests, per_dataset, sweep, tau_grid)
from erag.config import RunConfig, SEED  # noqa: E402

# Categorical slots 1-4 of the validated default palette (light mode), fixed order per system.
COLORS = {"A": "#257de0", "B": "#f47230", "C": "#00b894", "D": "#f2a600"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def pct(x):
    return f"{100 * x:.1f}"


def write_tables(m, tests, pdset, tau, out):
    lines = [f"# Main results (test set, N = {m['A']['n']}, tau = {tau})", "",
             "| System | Accuracy (all) | Coverage | Accuracy (answered) | Wrong-answer rate | "
             "Abstention rate | Time / question (s) | Unparsed |",
             "|---|---|---|---|---|---|---|---|"]
    for s in SYSTEMS:
        r = m[s]
        cell = lambda k: f"{pct(r[k]['value'])} [{pct(r[k]['ci95'][0])}, {pct(r[k]['ci95'][1])}]"
        t = r["time_per_q_s"]
        lines.append(f"| {s}. {NAMES[s]} | {cell('accuracy_all')} | {cell('coverage')} | "
                     f"{cell('accuracy_answered')} | {cell('wrong_rate')} | {cell('abstention_rate')} | "
                     f"{t['value']:.2f} [{t['ci95'][0]:.2f}, {t['ci95'][1]:.2f}] | {r['n_invalid']} |")
    lines += ["", "Percentages with 95% bootstrap CIs (10,000 resamples). Abstentions count as not correct.",
              "", "# Paired tests (exact McNemar, Holm-corrected)", "",
              "| Comparison | Metric | Difference (pp) | 95% CI (pp) | Only 1st | Only 2nd | p | p (Holm) |",
              "|---|---|---|---|---|---|---|---|"]
    for t in tests:
        lines.append(f"| {t['comparison']} | {t['metric']} | {100 * t['diff']:+.1f} | "
                     f"[{100 * t['diff_ci95'][0]:+.1f}, {100 * t['diff_ci95'][1]:+.1f}] | "
                     f"{t['only_first']} | {t['only_second']} | {t['p_mcnemar']:.4f} | {t['p_holm']:.4f} |")
    lines += ["", "# Per dataset (accuracy over all / wrong-answer rate / coverage, %)", "",
              "| Dataset | n | " + " | ".join(f"{s}" for s in SYSTEMS) + " |",
              "|---|---|" + "---|" * len(SYSTEMS)]
    for ds, r in pdset.items():
        lines.append(f"| {ds} | {r['n']} | " + " | ".join(
            f"{pct(r[s]['accuracy_all'])} / {pct(r[s]['wrong_rate'])} / {pct(r[s]['coverage'])}"
            for s in SYSTEMS) + " |")
    with open(os.path.join(out, "tables.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def charts(m, sw, tau, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK})

    # Figure 2: four metrics as small multiples, one bar per system, 95% CI whiskers
    keys = [("accuracy_all", "Accuracy (all questions)"), ("wrong_rate", "Wrong-answer rate"),
            ("coverage", "Coverage"), ("accuracy_answered", "Accuracy (answered only)")]
    fig, axes = plt.subplots(1, 4, figsize=(11, 2.9), sharey=True)
    for ax, (k, title) in zip(axes, keys):
        for i, s in enumerate(SYSTEMS):
            v = m[s][k]["value"] * 100
            lo, hi = (x * 100 for x in m[s][k]["ci95"])
            ax.bar(i, v, width=0.62, color=COLORS[s], edgecolor="white", linewidth=2)
            ax.errorbar(i, v, yerr=[[v - lo], [hi - v]], color=INK2, capsize=3, linewidth=1)
            ax.text(i, hi + 2, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5, color=INK)
        ax.set_xticks(range(4), SYSTEMS)
        ax.set_title(title, fontsize=9, color=INK, loc="left")
        ax.set_ylim(0, 112)
        _style(ax)
    axes[0].set_ylabel("% of test questions", fontsize=8, color=INK2)
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLORS[s]) for s in SYSTEMS]
    fig.legend(handles, [f"{s}: {NAMES[s]}" for s in SYSTEMS], loc="lower center", ncol=4,
               frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(os.path.join(out, "fig_main_metrics.png"), dpi=200)
    plt.close(fig)

    # Figure 3: post-hoc coverage vs accuracy-on-answered across tau (test set, descriptive)
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    for s in ("C", "D"):
        rows = sorted([r for r in sw if r["system"] == s], key=lambda r: r["coverage"])
        ax.plot([r["coverage"] * 100 for r in rows], [r["accuracy_answered"] * 100 for r in rows],
                color=COLORS[s], linewidth=2, marker="o", markersize=4, label=f"{s}: {NAMES[s]}")
        sel = next(r for r in rows if abs(r["tau"] - tau) < 1e-9)
        ax.plot(sel["coverage"] * 100, sel["accuracy_answered"] * 100, marker="o", markersize=9,
                markerfacecolor=COLORS[s], markeredgecolor="white", markeredgewidth=2)
    ax.plot(100, m["B"]["accuracy_answered"]["value"] * 100, marker="s", markersize=8,
            color=COLORS["B"], markeredgecolor="white", markeredgewidth=2, linestyle="none",
            label="B: Simple RAG")
    ax.plot(100, m["A"]["accuracy_answered"]["value"] * 100, marker="D", markersize=7,
            color=COLORS["A"], markeredgecolor="white", markeredgewidth=1.5, linestyle="none",
            label="A: LLM only")
    ax.set_ylim(55, 95)
    ax.set_xlim(8, 104)
    ax.set_xlabel("Coverage (% answered)", fontsize=8, color=INK2)
    ax.set_ylabel("Accuracy on answered (%)", fontsize=8, color=INK2)
    ax.set_title(f"Threshold sweep on test (post hoc; large dots = tau {tau} fixed on tuning set)",
                 fontsize=8, loc="left")
    ax.legend(frameon=False, fontsize=7.5)
    _style(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_threshold_sweep.png"), dpi=200)
    plt.close(fig)

    # Figure 4: time per question
    fig, ax = plt.subplots(figsize=(4.4, 2.6))
    for i, s in enumerate(SYSTEMS):
        v = m[s]["time_per_q_s"]["value"]
        ax.barh(i, v, height=0.6, color=COLORS[s], edgecolor="white", linewidth=2)
        ax.text(v, i, f"  {v:.1f} s", va="center", fontsize=8, color=INK)
    ax.set_yticks(range(4), [f"{s}: {NAMES[s]}" for s in SYSTEMS])
    ax.invert_yaxis()
    ax.set_xlabel("Mean seconds per question (Colab T4)", fontsize=8, color=INK2)
    _style(ax)
    ax.yaxis.grid(False)
    ax.xaxis.grid(True, color=GRID)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_time.png"), dpi=200)
    plt.close(fig)


def hallucination_sheet(trace, outs, out, corpus_path):
    """50 answered items with evidence, blinded: system and gold answer hidden.
    25 random questions that C answered, then 25 random other questions answered by B.
    No question appears twice."""
    import pandas as pd
    rng = random.Random(SEED)
    idx = list(range(len(trace)))
    pick_c = rng.sample([i for i in idx if outs[i]["C"]["status"] != "abstain"], 25)
    rest = [i for i in idx if i not in set(pick_c)]
    rng.shuffle(rest)
    pick_b = rest[:25]
    items = [(i, "B") for i in pick_b] + [(i, "C") for i in pick_c]
    rng.shuffle(items)

    corpus = pd.read_parquet(corpus_path, columns=["id", "title", "content"]).set_index("id")
    bench_opts = json.load(open(os.path.join(out, "_options.json"), encoding="utf-8"))
    rows, key = [], []
    for n, (i, s) in enumerate(items, 1):
        rec, o = trace[i], outs[i][s]
        rnd = rec["round1"] if o["round"] == 1 else rec["round2"]
        opts = bench_opts[rec["uid"]]
        ev = "\n\n".join(f"[{j + 1}] ({corpus.loc[d, 'title']}) {corpus.loc[d, 'content']}"
                         for j, d in enumerate(rnd["doc_ids"]))
        rows.append({"item": f"H{n:02d}", "question": opts["question"],
                     "options": "\n".join(f"{k}. {v}" for k, v in opts["options"].items()),
                     "model_answer": f"{o['pred']}. {opts['options'].get(o['pred'], '')}" if o["pred"] else "(unparsed)",
                     "model_output": o["raw"], "cited_passages": str(o["citations"]),
                     "evidence_passages": ev,
                     "label (supported / unsupported)": "", "notes": ""})
        key.append({"item": f"H{n:02d}", "uid": rec["uid"], "system": s, "round": o["round"],
                    "gold": rec["answer"], "pred": o["pred"], "status": o["status"]})
    df = pd.DataFrame(rows)
    path = os.path.join(out, "hallucination_sheet_BLINDED.xlsx")
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        df.to_excel(xw, index=False, sheet_name="label_me")
        ws = xw.sheets["label_me"]
        from openpyxl.styles import Alignment
        widths = {"A": 7, "B": 45, "C": 35, "D": 25, "E": 40, "F": 12, "G": 90, "H": 18, "I": 25}
        for col, w in widths.items():
            ws.column_dimensions[col].width = w
        for row in ws.iter_rows(min_row=2):
            for c in row:
                c.alignment = Alignment(wrap_text=True, vertical="top")
        from openpyxl.worksheet.datavalidation import DataValidation
        dv = DataValidation(type="list", formula1='"supported,unsupported"', allow_blank=True)
        ws.add_data_validation(dv)
        dv.add(f"H2:H{len(df) + 1}")
        ws.freeze_panes = "B2"
        info = xw.book.create_sheet("instructions", 0)
        for line in [
            "Task: decide whether the MODEL ANSWER is supported by the EVIDENCE PASSAGES.",
            "supported = at least one passage states or directly implies the model's answer.",
            "unsupported = the passages are off-topic, only related to the topic, or contradict the answer.",
            "Judge support by the evidence only, NOT whether the answer is medically correct.",
            "Read all five passages, not only the cited ones. If unsure, choose unsupported and add a note.",
            "Choose a label in column H of the sheet 'label_me' for all 50 rows. Do not open the KEY file first.",
            "Research prototype, not medical advice."]:
            info.append([line])
        info.column_dimensions["A"].width = 110
    with open(os.path.join(out, "hallucination_KEY_do_not_open_before_labelling.json"), "w") as f:
        json.dump(key, f, indent=1)


def failure_candidates(trace, outs, out, opts_map):
    """Exports real failure cases for manual error analysis (no categorisation here)."""
    cases = []
    for rec, o in zip(trace, outs):
        tags = []
        if o["C"]["status"] == "wrong":
            tags.append("C wrong")
        if o["C"]["status"] == "abstain" and o["B"]["status"] == "correct":
            tags.append("C abstained but B was correct")
        if o["B"]["status"] == "wrong" and o["A"]["status"] == "correct":
            tags.append("retrieval hurt (A right, B wrong)")
        if o["C"]["round"] == 2 and o["C"]["status"] == "wrong" and o["B"]["status"] == "correct":
            tags.append("re-search turned right into wrong")
        if tags:
            cases.append({"uid": rec["uid"], "tags": tags, "gold": rec["answer"],
                          "question": opts_map[rec["uid"]]["question"],
                          "options": opts_map[rec["uid"]]["options"],
                          "A": rec["A"]["pred"], "B": rec["round1"]["pred"],
                          "C": o["C"]["pred"], "C_status": o["C"]["status"], "C_round": o["C"]["round"],
                          "p1": rec["round1"]["p_sufficient"], "p2": rec["round2"]["p_sufficient"],
                          "rewrite": rec["round2"]["query"], "round1": rec["round1"],
                          "round2": rec["round2"]})
    with open(os.path.join(out, "failure_candidates.json"), "w", encoding="utf-8") as f:
        json.dump(cases, f, indent=1, ensure_ascii=False)
    return len(cases)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--benchmark", required=True)
    ap.add_argument("--corpus", required=True)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    tau = json.load(open(os.path.join(a.results_dir, "tau.json")))["tau"]
    trace = load_trace(os.path.join(a.results_dir, "test_trace.jsonl"))
    if len(trace) != 300:
        print(f"WARNING: test trace has {len(trace)} questions, expected 300")
    bench = json.load(open(a.benchmark, encoding="utf-8"))
    opts_map = {r["uid"]: bench[r["dataset"]][r["qid"]] for r in trace}
    json.dump(opts_map, open(os.path.join(a.out_dir, "_options.json"), "w", encoding="utf-8"))

    outs = outcomes(trace, tau)
    m = metrics_with_ci(outs)
    tests = paired_tests(outs)
    pdset = per_dataset(outs, trace)
    sw = sweep(trace, tau_grid(RunConfig()))
    summary = {"tau": tau, "n": len(trace), "metrics": m, "paired_tests": tests,
               "per_dataset": pdset, "sweep_post_hoc": sw,
               # C searches a second time exactly when round-1 evidence was graded insufficient
               "c_second_search_rate": sum(o["D"]["status"] == "abstain" for o in outs) / len(outs)}
    json.dump(summary, open(os.path.join(a.out_dir, "summary.json"), "w"), indent=1)
    write_tables(m, tests, pdset, tau, a.out_dir)
    charts(m, sw, tau, a.out_dir)
    if os.path.exists(os.path.join(a.out_dir, "hallucination_sheet_BLINDED.xlsx")):
        print("hallucination sheet already exists: kept, so manual labels are never overwritten")
    else:
        hallucination_sheet(trace, outs, a.out_dir, a.corpus)
    n = failure_candidates(trace, outs, a.out_dir, opts_map)
    print(open(os.path.join(a.out_dir, "tables.md"), encoding="utf-8").read())
    print(f"{n} failure candidates exported")


if __name__ == "__main__":
    main()
