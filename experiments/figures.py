"""Figures for the writeup.

Figure 1 is the cover image and carries the whole argument: score against the
per-task cap ratio, one curve per total budget. It shows the plateau, the cliff
just past r = 1, and where a constant-cap configuration sits on it.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

INK = "#1b1b1f"
GRID = "#d9d9de"
ACCENT = "#c2352b"


def style(ax):
    ax.set_facecolor("white")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK, labelsize=9, length=3, color=GRID)
    ax.grid(True, color=GRID, lw=0.6, alpha=0.7)
    ax.set_axisbelow(True)
    for lbl in ax.get_xticklabels() + ax.get_yticklabels():
        lbl.set_color(INK)


def fig_cap_ratio(theory_path, out):
    d = json.load(open(theory_path))
    rows = d["rows"]
    fig, ax = plt.subplots(figsize=(8.2, 5.0), dpi=200)
    style(ax)

    cmap = plt.cm.viridis(np.linspace(0.12, 0.86, len(rows)))
    for row, col in zip(rows, cmap):
        r = np.array(row["grid"])
        v = np.array(row["vals"])
        peak = v.max()
        if peak <= 0:
            continue
        ax.plot(r, v / peak, lw=1.9, color=col,
                label=f"budget = {row['B']/1e6:.2f}M expansions")

    ax.axvline(1.0, color=INK, lw=1.1, ls="--", alpha=0.75)
    ax.text(1.03, 0.06, "predicted optimum\n$r^*\\!=\\!1$", fontsize=8.5,
            color=INK, va="bottom")
    ax.axvline(1.67, color=ACCENT, lw=1.6)
    ax.text(1.75, 0.93, "constant-cap\nconfiguration", fontsize=8.5,
            color=ACCENT, va="top")

    ax.set_xscale("log")
    ax.set_xticks([0.2, 0.4, 0.7, 1.0, 1.67, 3.0, 6.0])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlim(0.15, 6.0)
    ax.set_ylim(0, 1.06)
    ax.set_xlabel("per-task cap, as a multiple of the per-task budget share  "
                  "$r = c\\,/\\,(B/N)$", fontsize=10.5, color=INK)
    ax.set_ylabel("score, relative to the best cap at that budget", fontsize=10.5, color=INK)
    ax.set_title("Test-time compute on ARC-AGI-2: a flat plateau, then a cliff",
                 fontsize=13, color=INK, pad=12, loc="left")
    ax.legend(frameon=False, fontsize=8.5, loc="lower left", labelcolor=INK)
    fig.text(0.012, 0.015,
             "1000 ARC-AGI-2 training tasks, budgeted program search. "
             "Halving the cap costs ~4% of score; doubling it costs ~23%.",
             fontsize=8, color="#5a5a63")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    print("wrote", out)


def fig_cost_distribution(profile_path, out):
    from experiments.deadline import Task
    profs = [p for p in json.load(open(profile_path)) if "error" not in p]
    tasks = [Task(p) for p in profs]
    solve = np.array([t.solve_cost() if t.solve_cost() is not None else np.nan
                      for t in tasks], dtype=float)
    used = np.array([t.used for t in tasks], dtype=float)
    ok = ~np.isnan(solve)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.6, 4.2), dpi=200)
    for ax in (a1, a2):
        style(ax)

    a1.scatter(used[~ok], np.full((~ok).sum(), 0.5), s=7, alpha=0.20,
               color="#8a8a94", label=f"never solved (n={int((~ok).sum())})")
    a1.scatter(used[ok], np.maximum(solve[ok], 1), s=16, alpha=0.85,
               color=ACCENT, label=f"solved (n={int(ok.sum())})")
    a1.set_xscale("log")
    a1.set_yscale("log")
    a1.set_xlabel("compute consumed if run to termination (expansions)", fontsize=9.5)
    a1.set_ylabel("compute needed to get it right", fontsize=9.5)
    a1.set_title("Almost all compute buys nothing", fontsize=11.5, loc="left", pad=10)
    a1.legend(frameon=False, fontsize=8.5, loc="upper left", labelcolor=INK)

    s = np.sort(solve[ok])
    a2.step(s, np.arange(1, len(s) + 1) / len(tasks) * 100, where="post",
            color=ACCENT, lw=2)
    a2.set_xscale("log")
    a2.set_xlabel("per-task cap (expansions)", fontsize=9.5)
    a2.set_ylabel("% of all tasks solved", fontsize=9.5)
    a2.set_title("Solve cost spans three orders of magnitude",
                 fontsize=11.5, loc="left", pad=10)
    for q, lab in ((50, "median"), (90, "p90")):
        v = np.percentile(s, q)
        a2.axvline(v, color=INK, ls=":", lw=1)
        a2.text(v * 1.1, 0.4, f"{lab}\n{int(v):,}", fontsize=8, color=INK)

    fig.tight_layout()
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    print("wrote", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--theory", default="results/theory_training.json")
    ap.add_argument("--profile", default="results/profile_training_cap60000_d3.json")
    ap.add_argument("--outdir", default="paper/figures")
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    if os.path.exists(a.theory):
        fig_cap_ratio(a.theory, os.path.join(a.outdir, "fig1_cap_ratio.png"))
    if os.path.exists(a.profile):
        fig_cost_distribution(a.profile, os.path.join(a.outdir, "fig2_cost_distribution.png"))


if __name__ == "__main__":
    main()
