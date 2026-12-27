"""Figure of experiment E8: python plot_E8_pendulum_explainability.py <raw folder of exp_E8 --raw> <output folder>"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

raw, out = map(Path, sys.argv[1:3])
BLUE, ORANGE, INK, MUTED = "#257de0", "#f47230", "#191919", "#666666"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
PI = ([0, np.pi, 2 * np.pi], ["0\n(upright)", r"$\pi$" + "\n(down)", r"$2\pi$" + "\n(upright)"])
runs = [np.load(f) for f in sorted(raw.glob("e8_4*.npz"))]
d = runs[0]  # seed 42


def save(fig, name):
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(out / f"{name}.png", dpi=130, bbox_inches="tight")


# (a) map of agents: center = where the agent is valid, color = gravity effect it has learned
fig, ax = plt.subplots(figsize=(3.3, 2.7))
theta = np.arctan2(d["mean"][:, 1], d["mean"][:, 0]) % (2 * np.pi)
effect = -np.sin(theta) * d["coef"][:, 0, 2] + np.cos(theta) * d["coef"][:, 1, 2]
cmap = LinearSegmentedColormap.from_list("div", ["#1757ac", "#84b9f3", "#dcdcdc", "#f5a3a3", "#ec4647"])
s = ax.scatter(theta, d["mean"][:, 2], c=effect, cmap=cmap, vmin=-0.75, vmax=0.75, s=16, edgecolors="white", linewidths=0.3)
fig.colorbar(s, ax=ax, extend="both", ticks=[-0.75, 0, 0.75]).set_label(r"Learned $\partial\Delta\dot\theta/\partial\theta$")
ax.set(xlabel=r"Angle $\theta$", ylabel=r"Angular velocity $\dot\theta$", xlim=(0, 2 * np.pi))
ax.set_xticks(*PI)
save(fig, "explain_agent_map")

# (b) effect of angular velocity on cos(theta): exact, kCELL, single linear model
fig, ax = plt.subplots(figsize=(3.0, 2.7))
q = d["q"]
angle = (q[:, 0] + 0.05 * (q[:, 1] + 0.05 * (15 * np.sin(q[:, 0]) + 3 * q[:, 2]))) % (2 * np.pi)
o = np.argsort(angle)
ax.plot(angle, d["J_kcell"][:, 1, 0], ".", ms=2, color=BLUE, alpha=0.35, rasterized=True, label="kCELL")
ax.plot(angle[o], d["J_global_rls"][o, 1, 0], color=ORANGE, lw=2, label="Global RLS")
ax.plot(angle[o], d["J"][o, 1, 0], color=INK, lw=1.4, ls="--", label="Exact physics")
ax.set(xlabel=r"Next angle", ylabel=r"$\partial\Delta\cos\theta/\partial\dot\theta$", ylim=(-0.1, 0.1), xlim=(0, 2 * np.pi))
ax.set_xticks(*PI)
ax.legend(frameon=False, fontsize=8, markerscale=4, loc="upper left", handlelength=1.6)
save(fig, "explain_velocity_effect")

# (c) error of the explanation by distance to the nearest agent, all seeds
fig, ax = plt.subplots(figsize=(3.0, 2.7))
curves = []
for r in runs:
    e = np.abs(r["J_kcell"] - r["J"]).mean((1, 2))
    curves.append([e[b].mean() for b in np.array_split(np.argsort(r["dist"]), 10)])
m, sd = np.mean(curves, 0), np.std(curves, 0, ddof=1)
x = np.arange(1, 11)
ax.fill_between(x, m - sd, m + sd, color=BLUE, alpha=0.18, lw=0)
ax.plot(x, m, "-o", color=BLUE, lw=2, ms=5)
g = np.mean([np.abs(r["J_global_rls"] - r["J"]).mean() for r in runs])
ax.axhline(g, color=ORANGE, lw=2)
ax.text(1, g + 0.0012, "Global RLS (average)", color=INK, fontsize=8)
ax.text(5.2, m[5] - 0.006, "kCELL", color=INK, fontsize=8)
ax.set(xlabel="Distance to nearest agent (decile)", ylabel="Mean sensitivity error", ylim=(0, None), xticks=[1, 4, 7, 10])
save(fig, "explain_error_distance")
print("deciles", m.round(4), "sd", sd.round(4), "global", round(float(g), 4))
