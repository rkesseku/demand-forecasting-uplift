"""Builds the architecture and confounding diagrams for brief.qmd.
Other figures: backtest_metrics and cate_diagnostics are copies of ../*.png
produced by `python -m demand_uplift report --seed 42`. coverage_study is redrawn at print
size from ../results/coverage_study.json and coverage_raw.csv (the original is
../results/coverage_study.png from `python -m demand_uplift coverage`)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"],
                     "mathtext.fontset": "stix"})
from matplotlib.patches import FancyBboxPatch

ACC = "#1f4e9e"; LIGHT = "#eef3fb"; GREY = "#555555"; RED = "#b03a2e"


def box(ax, x, y, w, h, text, fc=LIGHT, ec=ACC, fs=9, bold=False, tc="black"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=fc, ec=ec, lw=1.4))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", color=tc)


def arrow(ax, p, q, color=GREY, style="-|>", lw=1.4, ls="-"):
    ax.annotate("", xy=q, xytext=p,
                arrowprops=dict(arrowstyle=style, color=color, lw=lw, ls=ls, shrinkA=0, shrinkB=0))


# ---------- architecture ----------
fig, ax = plt.subplots(figsize=(10, 4.9)); ax.set_xlim(0, 10); ax.set_ylim(0, 5); ax.axis("off")
box(ax, 0.2, 2.0, 2.0, 1.0, "data.py\nSynthetic generator\n(confounded promos,\nknown true effect)", fc=ACC, tc="white", bold=True, fs=8.5)
box(ax, 2.7, 3.45, 2.2, 1.1, "features.py (XGBoost)\nLeakage-safe lags\n(every lag >= horizon)", fs=8.5)
box(ax, 5.3, 3.45, 2.6, 1.1, "forecast.py\nSeasonalNaive, AutoETS,\nAutoARIMA, Prophet,\nXGBoost+CQR, Ensemble", fs=7.5)
box(ax, 8.2, 3.45, 1.6, 1.1, "Rolling-origin\nbacktest\nMASE, sMAPE,\ncoverage", fs=8)
box(ax, 2.7, 0.4, 2.2, 1.5, "causal.py\nNaive, regression, DML,\nDR learner, causal forest,\nown AIPW, T-/X-learner", fs=8.5)
box(ax, 5.4, 0.4, 2.4, 1.5, "Checks against truth\nCATE calibration,\nuplift curve,\nDoWhy graph + 3 refuters", fs=8.5)
box(ax, 8.2, 0.4, 1.6, 1.5, "report.py\nreport.md,\nresults.json,\nfigures", fc="#dbe6f7", bold=True, fs=8.5)
arrow(ax, (2.1, 2.7), (2.7, 3.9)); arrow(ax, (4.9, 4.0), (5.3, 4.0)); arrow(ax, (7.9, 4.0), (8.2, 4.0))
arrow(ax, (2.1, 2.3), (2.7, 1.3)); arrow(ax, (4.9, 1.15), (5.4, 1.15)); arrow(ax, (7.8, 1.15), (8.2, 1.15))
arrow(ax, (9.0, 3.45), (9.0, 1.9))
# statsforecast models and Prophet read the raw series directly; only XGBoost uses features.py
arrow(ax, (2.2, 2.75), (5.9, 3.45))
ax.text(3.0, 2.72, "raw series (statsforecast, Prophet)", color=GREY, fontsize=7.5, va="top", rotation=10, rotation_mode="anchor")
ax.text(0.2, 4.5, "Question 1:\nhow much will\nwe sell?\n(forecasting, top row)", color="black", fontsize=9, fontweight="bold", va="top")
ax.text(0.2, 1.55, "Question 2:\nwhat did the\npromo cause?\n(causal, bottom row)", color="black", fontsize=9, fontweight="bold", va="top")
ax.text(5.0, 0.05, "CLI: python -m demand_uplift {generate, backtest, causal, coverage, report}", ha="center", fontsize=8.5, color=GREY, style="italic")
fig.savefig("figures/architecture.png", dpi=300, bbox_inches="tight"); plt.close(fig)

# ---------- confounding ----------
fig, axs = plt.subplots(1, 2, figsize=(10, 3.7), gridspec_kw=dict(width_ratios=[1.05, 1]))
ax = axs[0]; ax.set_xlim(0, 10); ax.set_ylim(0, 6); ax.axis("off")
box(ax, 2.5, 4.2, 5.0, 1.3, "Expected demand\n(season, weekday, store, price)", fc="#fdf0ee", ec=RED, fs=9)
box(ax, 0.3, 0.6, 2.8, 1.2, "Promotion\nrunning?", fs=9.5, bold=True)
box(ax, 6.9, 0.6, 2.8, 1.2, "Units sold", fs=9.5, bold=True)
arrow(ax, (4.0, 4.2), (2.0, 1.8), color=RED, lw=2); arrow(ax, (6.0, 4.2), (8.2, 1.8), color=RED, lw=2)
arrow(ax, (3.1, 1.2), (6.9, 1.2), color=ACC, lw=2.6)
ax.text(5.0, 1.45, "true effect", ha="center", fontsize=8.5, color=ACC, fontweight="bold")
ax.text(1.0, 3.2, "promos are\nscheduled when\ndemand is high", fontsize=8, color=RED, ha="center")
ax.text(9.0, 3.2, "high demand\nraises sales\nanyway", fontsize=8, color=RED, ha="center")
ax.set_title("Why the naive comparison misleads", fontsize=10.5, color="black")
ax = axs[1]
labs = ["True\neffect", "Naive\ncomparison"]; vals = [23.989, 56.829]
ax.bar(labs, vals, color=[ACC, RED], width=0.55)
for i, v in enumerate(vals): ax.text(i, v + 1.2, f"{v:.1f}", ha="center", fontsize=10, fontweight="bold")
ax.text(1, 30, "+137%\ntoo high", ha="center", color="white", fontsize=10, fontweight="bold")
ax.set_ylim(0, 66); ax.set_ylabel("extra units per promo day"); ax.spines[["top", "right"]].set_visible(False)
ax.set_title("Seed-42 synthetic data", fontsize=10.5, color="black")
fig.tight_layout(); fig.savefig("figures/confounding.png", dpi=300, bbox_inches="tight"); plt.close(fig)


# ---------- coverage study (print-readable redraw of ../results/coverage_study.png) ----------
import json
import numpy as np
import pandas as pd

summ = pd.DataFrame(json.load(open("../results/coverage_study.json"))["summary"])
raw = pd.read_csv("../results/coverage_raw.csv")
methods = list(dict.fromkeys(summ["method"]))[::-1]
modes = {"fixed": ("default (<=100 rounds)", ACC), "es": ("early stopping (<=1,000 rounds)", "#e69f00")}
off = {"fixed": -0.16, "es": 0.16}
plt.rcParams.update({"font.size": 9.5})
fig, (a, b) = plt.subplots(1, 2, figsize=(8.6, 3.7), gridspec_kw={"width_ratios": [1, 1]})
for mode, (lab, col) in modes.items():
    s = summ[summ["nuisance"] == mode].set_index("method").reindex(methods)
    y = np.arange(len(methods)) + off[mode]
    a.errorbar(s["coverage_ate"], y,
               xerr=[(s["coverage_ate"] - s["coverage_ate_lo"]).clip(lower=0),
                     (s["coverage_ate_hi"] - s["coverage_ate"]).clip(lower=0)],
               fmt="o", ms=4, capsize=2.5, color=col, label=lab)
a.axvline(0.95, color="black", ls="--", lw=0.8, label="nominal 0.95")
a.set_yticks(np.arange(len(methods))); a.set_yticklabels(methods)
a.set_xlim(-0.03, 1.03)
a.set_xlabel("share of 50 data sets whose 95% CI covers the true ATE")
a.set_title("Interval coverage (bars: Wilson 95%)", fontsize=10)
a.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.0), frameon=True, framealpha=0.95, edgecolor="none")
a.spines[["top", "right"]].set_visible(False)
ml = [m for m in methods if m in ("LinearDML", "LinearDML-het", "DRLearner", "CausalForestDML", "AIPW")]
for mode, (lab, col) in modes.items():
    g = raw[raw["nuisance"] == mode]
    for i, m in enumerate(ml):
        r = g[g["method"] == m]
        rel = 100 * (r["estimate"] - r["true_ate"]) / r["true_ate"]
        jit = np.random.default_rng(i).uniform(-0.06, 0.06, len(rel))
        b.scatter(rel, i + off[mode] + jit, s=8, alpha=0.5, color=col)
        b.plot([rel.mean()] * 2, [i + off[mode] - 0.13, i + off[mode] + 0.13], color="black", lw=2)
b.axvline(0, color=RED, ls="--", lw=0.8)
b.set_yticks(np.arange(len(ml))); b.set_yticklabels(ml)
b.set_xlabel("error vs true ATE (%), one dot per data set, bar = mean")
b.set_title("Bias across data sets", fontsize=10)
b.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig("figures/coverage_study.png", dpi=300, bbox_inches="tight"); plt.close(fig)
