#!/usr/bin/env python3
"""Compact schematic: expected touch positions for the same button.

A 16:9 screen with a shared button; translucent dot clusters show the expected
contact positions for driver (blue) and passenger (red), with the horizontal
offset between their means annotated.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, Rectangle

import os
FIGS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "eval", "figs")
CD, CP = "#4477aa", "#c62828"
rng = np.random.default_rng(84)

H = 0.5625  # 16:9 screen height in normalized-x units
fig, ax = plt.subplots(figsize=(3.4, 1.98))
fig.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.0)
ax.set_xlim(0, 1)
ax.set_ylim(0, H)
ax.set_aspect("equal")
ax.axis("off")

ax.add_patch(Rectangle((0.012, 0.012), 0.976, H - 0.024, fc="#eef1f4",
                       ec="#9aa4ad", lw=0.7, zorder=0))
# simple display chrome so the panel reads as a screen
ax.add_patch(Rectangle((0.012, H - 0.070), 0.976, 0.058, fc="#dde3e8",
                       ec="none", zorder=0.5))
ax.add_patch(FancyBboxPatch((0.43, 0.030), 0.14, 0.012,
                            boxstyle="round,pad=0.0,rounding_size=0.006",
                            fc="#c3cbd2", ec="none", zorder=0.5))

# shared button
bx, by, bw, bh = 0.325, 0.198, 0.35, 0.185
ax.add_patch(FancyBboxPatch((bx, by), bw, bh,
                            boxstyle="round,pad=0.004,rounding_size=0.02",
                            fc="white", ec="#44505a", lw=0.8, zorder=1))
ax.text(bx + bw / 2, by + 0.020, "Button", ha="center", va="bottom",
        fontsize=7.4, color="#2f3a44", zorder=2)

# expected contact clusters (example offset of 0.08 screen widths)
mx_d, mx_p = 0.460, 0.540
my = 0.308
for mx, color in ((mx_d, CD), (mx_p, CP)):
    xs = rng.normal(mx, 0.018, 45)
    ys = rng.normal(my, 0.016, 45)
    xs = np.clip(xs, bx + 0.012, bx + bw - 0.012)
    ys = np.clip(ys, by + 0.012, by + bh - 0.012)
    ax.scatter(xs, ys, s=3.2, color=color, alpha=0.55, linewidths=0, zorder=3)
    ax.scatter([mx], [my], s=14, color=color, edgecolor="white",
               linewidth=0.5, zorder=4)

# role labels with leaders to the expected contact clusters
ax.annotate("Driver", xy=(mx_d - 0.010, my), xytext=(0.292, my),
            color=CD, fontsize=8.6, ha="right", va="center",
            arrowprops=dict(arrowstyle="-", lw=0.5, color=CD, alpha=0.6,
                            shrinkA=2, shrinkB=1))
ax.annotate("Passenger", xy=(mx_p + 0.010, my), xytext=(0.708, my),
            color=CP, fontsize=8.6, ha="left", va="center",
            arrowprops=dict(arrowstyle="-", lw=0.5, color=CP, alpha=0.6,
                            shrinkA=2, shrinkB=1))
ax.text(0.040, 0.058, "driver side", color="#8a949c", fontsize=6.6, ha="left")
ax.text(0.960, 0.058, "passenger side", color="#8a949c", fontsize=6.6,
        ha="right")

os.makedirs(FIGS, exist_ok=True)
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(FIGS, f"driver_passenger_button.{ext}"), dpi=300,
                bbox_inches="tight", pad_inches=0.005)
plt.close(fig)
print("wrote eval/figs/schematic.pdf/png")
