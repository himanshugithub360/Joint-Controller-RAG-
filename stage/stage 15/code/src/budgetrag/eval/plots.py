# ====================================================================================================
# Stage 15: Statistics, figures and tables
# Source: src/budgetrag/eval/plots.py (reference copy; the code that runs is the original)
# Role in this stage: The thesis figures: F1-cost curves, depth/tier by hops, ablation bars, PPO training.
# ====================================================================================================

"""Stage 15 figures (matplotlib, PDF). Every function takes plain data frames and writes one file."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

STYLE = {"Oracle": dict(color="black", ls="--", marker=None),
         "Ours": dict(color="#1f4e9c", ls="-", marker="o", lw=2.0),
         "Ours w/o query emb.": dict(color="#17a2b8", ls="-", marker="D", lw=2.0),
         "B2 single-step": dict(color="#2e7d32", ls="-", marker="^"),
         "B4 Adaptive-RAG depth": dict(color="#8e6c00", ls="-", marker="v"),
         "B5 confidence stop": dict(color="#c62828", ls="-", marker="s"),
         "B6 RouteLLM tier": dict(color="#6a1b9a", ls="-", marker="P"),
         "B7 FrugalGPT cascade": dict(color="#ef6c00", ls="-", marker="X"),
         "B9 ours, tier L": dict(color="#455a64", ls=":", marker="o"),
         "B11 random": dict(color="#9e9e9e", ls="-", marker="."),}
AGENT_MARK = {"B12 Search-R1 3B PPO": "^", "B12 Search-R1 3B GRPO": "v", "B12 Search-R1 7B PPO": "*",
              "B12 Search-R1 7B GRPO": "p"}


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.titlesize": 9, "legend.fontsize": 6.5,
                         "pdf.fonttype": 42})
    return plt


def f1_cost(curves: pd.DataFrame, agents: pd.DataFrame, title: str, out: Path) -> None:
    """curves: label, budget, f1, cost (macro over a dataset group); agents: label, f1, cost (as run)."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(3.4, 3.6))
    for lab, sty in STYLE.items():
        x = curves[curves.label == lab].sort_values("budget")
        if x.empty:
            continue
        ax.plot(x.cost, x.f1, label=lab, markersize=3.2, linewidth=sty.get("lw", 1.1),
                **{k: v for k, v in sty.items() if k != "lw"})
    for lab, m in AGENT_MARK.items():
        x = agents[agents.label == lab]
        if not x.empty:
            ax.scatter(x.cost, x.f1, marker=m, s=34, color="#5d4037", label=lab.replace("B12 ", ""), zorder=5)
    ax.set_xscale("log", base=2)
    ax.set_xlabel(r"mean cost per question ($\times c_{\mathrm{ref}}$)")
    ax.set_ylabel("F1")
    ax.set_title(title)
    ax.grid(alpha=0.25)
    ax.legend(ncol=2, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def stacked_hops(df: pd.DataFrame, out: Path) -> None:
    """df: policy, hops, kind ('depth' | 'tier'), value, share (MuSiQue, one budget)."""
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.3), sharey=True)
    for ax, kind, vals, cols in ((axes[0], "depth", [0, 1, 2, 3], ["#e3f2fd", "#90caf9", "#42a5f5", "#0d47a1"]),
                                 (axes[1], "tier", ["S", "M", "L"], ["#ffe0b2", "#ffb74d", "#e65100"])):
        x = df[df.kind == kind]
        groups = [(p, h) for p in ("Ours", "Oracle") for h in sorted(x.hops.unique())]
        pos = np.arange(len(groups)) + np.repeat([0, 0.6], len(groups) // 2)
        bottom = np.zeros(len(groups))
        for v, c in zip(vals, cols):
            s = np.array([x[(x.policy == p) & (x.hops == h) & (x.value == v)].share.sum() for p, h in groups])
            ax.bar(pos, s, bottom=bottom, color=c, width=0.8, edgecolor="white", linewidth=0.4,
                   label=f"{'depth' if kind == 'depth' else 'tier'} {v}")
            bottom += s
        ax.set_xticks(pos, [f"{h}-hop" for _, h in groups], fontsize=6.5)
        ax.text(pos[len(groups) // 4 + 0], -0.2, "Ours", ha="center", transform=ax.get_xaxis_transform())
        ax.text(pos[3 * len(groups) // 4], -0.2, "Oracle", ha="center", transform=ax.get_xaxis_transform())
        ax.set_title("retrieval depth" if kind == "depth" else "answer tier")
        ax.legend(frameon=False, fontsize=6, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    axes[0].set_ylabel("share of questions")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def ablation_bars(df: pd.DataFrame, out: Path) -> None:
    """df: label, delta, ci (half-width), ordered top to bottom."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(3.4, 0.22 * len(df) + 0.7))
    y = np.arange(len(df))[::-1]
    col = np.where(df.delta.to_numpy() >= 0, "#2e7d32", "#c62828")
    ax.barh(y, df.delta, xerr=df.ci, color=col, height=0.6, error_kw=dict(lw=0.8, capsize=2))
    ax.set_yticks(y, df.label, fontsize=6.5)
    ax.axvline(0, color="black", lw=0.6)
    ax.set_xlabel("change in test AUC vs. full controller")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def training(curves: pd.DataFrame, beta: float, out: Path) -> None:
    """curves: seed, epoch, lambda, train_spend, auc (Stage 11 training_curves.csv)."""
    plt = _plt()
    fig, axes = plt.subplots(1, 3, figsize=(6.8, 1.9))
    for ax, col, lab in ((axes[0], "lambda", r"Lagrange multiplier $\lambda$"),
                         (axes[1], "train_spend", r"mean spend $\sum c_t/B_0$"),
                         (axes[2], "auc", "validation AUC")):
        for s, x in curves.groupby("seed"):
            x = x.dropna(subset=[col]).sort_values("epoch")
            ax.plot(x.epoch, x[col], lw=0.8, alpha=0.8, label=f"seed {s}")
        if col == "train_spend":
            ax.axhline(beta, color="black", ls="--", lw=0.7, label=r"limit $\beta$")
        ax.set_xlabel("epoch")
        ax.set_title(lab)
        ax.grid(alpha=0.25)
    axes[1].legend(frameon=False, fontsize=5.5)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


__all__ = ["f1_cost", "stacked_hops", "ablation_bars", "training"]
