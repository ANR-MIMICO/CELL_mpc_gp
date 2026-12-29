"""Figures of experiment E17: python plot_E17_planning.py <work folder of exp_E17 --work> <output folder>. Mean over the five models."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import cm
from matplotlib.colors import LogNorm

work, out = map(Path, sys.argv[1:3])
LAMS = (0.0, 1e-4, 5e-4, 1e-3, 5e-3, 1e-2, 5e-2, 0.1, 0.5, 1.0)
D = {l: [np.load(work / f"sweep_{s}_{l:g}.npz") for s in (42, 43, 44, 45, 46)] for l in LAMS}
names = [f"{l:g}" for l in LAMS]
norm = LogNorm(1e-4, 1.0)
color = {l: cm.plasma(norm(l) if l else 0.0) for l in LAMS}
plt.rcParams.update({"font.size": 14, "axes.labelsize": 15, "legend.fontsize": 11, "pdf.fonttype": 42, "axes.grid": True, "grid.alpha": 0.25})


def save(fig, name):
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


l2 = {l: np.stack([d["l2"] for d in D[l]]) for l in LAMS}  # (models, states, steps)
cost = {l: np.stack([d["cost"] for d in D[l]]) for l in LAMS}
act = {l: np.stack([d["act"] for d in D[l]]) for l in LAMS}

fig, ax = plt.subplots(figsize=(8, 5.5))
for l in LAMS:
    ax.plot(range(1, 21), l2[l].mean((0, 1)), color=color[l], lw=2, label=rf"$\lambda={l:g}$")
ax.set(xlabel="Horizon step", ylabel=r"Mean $\ell_2$ error of the plan", xlim=(1, 20), xticks=[1, 5, 10, 15, 20], ylim=(0, None))
ax.legend()
save(fig, "mae_horizon")

fig, ax = plt.subplots(figsize=(8, 5.5))
x = np.array([l2[l].mean((1, 2)) for l in LAMS])
y = np.array([cost[l].sum(2).mean(1) for l in LAMS])
ax.plot(x.mean(1), y.mean(1), "--", color="#666666", lw=1.2, zorder=1)
for i, l in enumerate(LAMS):
    ax.errorbar(x[i].mean(), y[i].mean(), yerr=y[i].std(ddof=1), xerr=x[i].std(ddof=1), fmt="o", ms=10, color=color[l], elinewidth=1, capsize=2, label=rf"$\lambda={l:g}$")
ax.set(xlabel=r"Mean trajectory $\ell_2$ error of the plan", ylabel="Mean cumulative task cost")
ax.legend()
save(fig, "cost_error_pareto")

for name, data, label in (("ae_boxplots", {l: l2[l].mean(2) for l in LAMS}, r"Mean trajectory $\ell_2$ error"),
                          ("activation_boxplots", act, "Mean activation over trajectory"),
                          ("cost_boxplots", {l: cost[l].sum(2) for l in LAMS}, "Cumulative task cost")):
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.boxplot([data[l].ravel() for l in LAMS], showfliers=False)
    ax.plot(range(1, 11), [data[l].mean() for l in LAMS], "--o", color="#1f77b4", label="Mean")
    ax.set_xticks(range(1, 11), names, rotation=30)
    ax.set(xlabel=r"Regularization weight $\lambda$", ylabel=label)
    ax.legend()
    save(fig, name)

fig, ax = plt.subplots(figsize=(8, 5.5))
base = cost[0.0].cumsum(2)
for l in LAMS[1:]:
    ax.plot(range(1, 21), 100 * (cost[l].cumsum(2).mean((0, 1)) / base.mean((0, 1)) - 1), color=color[l], lw=2, label=rf"$\lambda={l:g}$")
ax.set(xlabel="Horizon step", ylabel=r"Extra cumulative cost vs. $\lambda=0$ (%)", xlim=(1, 20), xticks=[1, 5, 10, 15, 20])
ax.legend()
save(fig, "cost_relative_gap_horizon")
