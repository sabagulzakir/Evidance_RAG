"""Draws the architecture diagram (Figure 1) used in the report."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

INK, INK2 = "#191919", "#666666"
FILL, EDGE = "#f3f6fb", "#9fb3cc"
C_COL, D_COL, ABST = "#00b894", "#f2a600", "#ec4647"

fig, ax = plt.subplots(figsize=(10, 4.6))
ax.set_xlim(0, 100)
ax.set_ylim(-1, 46)
ax.axis("off")


def box(x, y, w, h, text, edge=EDGE, fill=FILL, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2",
                                linewidth=1.2, edgecolor=edge, facecolor=fill))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8, color=INK,
            fontweight="bold" if bold else "normal", linespacing=1.35)


def arrow(x1, y1, x2, y2, label=None, color=INK2, lx=0, ly=0, ls="-"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=10,
                                 color=color, linewidth=1.2, linestyle=ls))
    if label:
        ax.text((x1 + x2) / 2 + lx, (y1 + y2) / 2 + ly, label, fontsize=7.5, color=color,
                ha="center", va="center", fontweight="bold")


box(1, 27, 13, 8, "Question\n(+ options)", bold=True)
box(19, 27, 17, 8, "Hybrid retrieval\nquestion only\nBM25 + bge-small/FAISS\nRRF -> top-5")
box(41, 27, 16, 8, "Sufficiency grader\nQwen: P(Yes) >= tau ?")
box(63, 27, 16, 8, "Answer with\ncitations [1]..[5]", edge=C_COL)
box(84, 27, 14, 8, "Output:\nletter + citations", bold=True)

box(41, 9, 16, 8, "Query rewrite\n(question only)\n-> retrieve again\n+ fuse with round 1")
box(63, 9, 16, 8, "Grade again\nP(Yes) >= tau ?")
box(84, 9, 14, 8, '"Insufficient\nevidence"\n(abstain)', edge=ABST)

arrow(14.6, 31, 18.6, 31)
arrow(36.6, 31, 40.6, 31)
arrow(57.6, 31, 62.6, 31, "yes", C_COL, ly=1.6)
arrow(79.6, 31, 83.6, 31)
arrow(49, 26.4, 49, 17.6, "no (C)", C_COL, lx=-4.5)
arrow(57.6, 13, 62.6, 13)
arrow(71, 17.6, 71, 26.4, "yes", C_COL, lx=2.5)
arrow(79.6, 13, 83.6, 13, "no", ABST, ly=1.6)
# D path: from the grader's left side, down and along the bottom to the abstain box
ax.plot([40.4, 38, 38, 91], [29, 29, 5, 5], color=D_COL, linewidth=1.2, linestyle="--")
ax.add_patch(FancyArrowPatch((91, 5), (91, 8.4), arrowstyle="-|>", mutation_scale=10,
                             color=D_COL, linewidth=1.2))
ax.text(64.5, 6.3, "no (D: ablation, no re-search) -> abstain", fontsize=7.5, color="#a87300",
        fontweight="bold", ha="center")

ax.text(1, 43.5, "Figure 1. Evidence-checked RAG (system C) and its ablation (D)", fontsize=10,
        color=INK, fontweight="bold")
ax.text(1, 40.5, "A = question -> answer (no retrieval).   B = retrieve -> answer (no grading).   "
        "B, C, D share the same retriever, model (Qwen2.5-7B-Instruct, 4-bit) and answer prompt.",
        fontsize=7.5, color=INK2)
ax.text(1, 0.5, "Retrieval never sees the answer options. tau is fixed on 50 tuning questions "
        "before any test question is run.", fontsize=7.5, color=INK2)

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "docs", "fig_architecture.png")
fig.savefig(out, dpi=220, bbox_inches="tight")
print("wrote", out)
