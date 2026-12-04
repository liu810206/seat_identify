#!/usr/bin/env python3
"""Redraw the ISI example figure from real stroke logs.

Two stacked panels share a 15-s time axis. Each touch is drawn as a bar
spanning its actual finger-contact interval; an inter-stroke interval (ISI)
is the idle time from the end of one stroke to the start of the next.
The driver excerpt is bursty (one long idle gap), the passenger excerpt is
dense and regular.
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "eval"))
from loglib import extract_strokes, parse_events  # noqa: E402

EV = os.path.join(BASE, "eval")
FIGS = os.path.join(EV, "figs")
CD, CP = "#4477aa", "#228833"
WIN = 15.0
meta = pd.read_csv(os.path.join(EV, "sessions_meta.csv"))


FSESS = json.load(open(os.path.join(BASE, "config", "figure_sessions.json")))


def strokes_of(uid):
    r = meta[meta.user_id == uid].iloc[0]
    st = extract_strokes(parse_events(os.path.join(BASE, r["log_path"])))
    s = [(x["t0"], x["t1"]) for x in st if x["t1"] > x["t0"]]
    return sorted(s)


def best_window(strokes, mode):
    t = np.array([a for a, _ in strokes])
    best, best_score = None, -1e9
    for t0 in t:
        idx = np.where((t >= t0) & (t <= t0 + WIN))[0]
        if len(idx) == 0:
            continue
        sel = [strokes[i] for i in idx]
        if mode == "driver":
            if len(sel) < 5 or (sel[-1][0] - sel[0][0]) < 0.8 * WIN:
                continue
            isi = np.array([sel[i + 1][0] - sel[i][1] for i in range(len(sel) - 1)])
            score = isi.max() - isi.mean()
        else:
            if len(sel) < 10 or (sel[-1][0] - sel[0][0]) < 0.85 * WIN:
                continue
            isi = np.array([max(sel[i + 1][0] - sel[i][1], 0) for i in range(len(sel) - 1)])
            score = -isi.std() + 0.05 * len(sel)
        if score > best_score:
            best_score, best = score, sel
    return best


driver = best_window(strokes_of(FSESS["isi_driver"]), "driver")
passenger = best_window(strokes_of(FSESS["isi_passenger"]), "passenger")
print(f"driver: {len(driver)} strokes, span {driver[-1][0]-driver[0][0]:.1f}s")
print(f"passenger: {len(passenger)} strokes, span {passenger[-1][0]-passenger[0][0]:.1f}s")


def panel(ax, sel, color, title, mode):
    t0 = sel[0][0] - 0.35
    ax.broken_barh([(a - t0, max(b - a, 0.05)) for a, b in sel], (0.0, 0.55),
                   facecolors=color, edgecolors=color, linewidth=0.3)
    ax.axhline(0.0, color="#555555", linewidth=0.6)
    ax.set_xlim(0, WIN)
    ax.set_ylim(-0.12, 1.14)
    ax.set_yticks([])
    for sp in ("left", "right", "top"):
        ax.spines[sp].set_visible(False)
    ax.grid(axis="x", color="#d9d9d9", linewidth=0.4)
    ax.set_axisbelow(True)
    ax.text(0.012, 1.03, title, transform=ax.transAxes, fontsize=7,
            color=color, fontweight="bold", va="top", ha="left")

    isi = np.array([max(sel[i + 1][0] - sel[i][1], 0.0) for i in range(len(sel) - 1)])
    if mode == "driver":
        i = int(np.argmax(isi))
    else:
        mids = [j for j in range(len(isi)) if sel[j][1] - t0 > 1.5 and sel[j + 1][0] - t0 < 0.72 * WIN]
        pool = mids if mids else list(range(len(isi)))
        i = max(pool, key=lambda j: isi[j])
    x0 = sel[i][1] - t0
    x1 = sel[i + 1][0] - t0
    # shade the annotated idle interval instead of drawing a tiny arrow
    ax.fill_between([x0, x1], 0.0, 0.55, color=color, alpha=0.18, linewidth=0)
    xm = (x0 + x1) / 2
    ax.plot([xm, xm], [0.57, 0.70], color="#666666", lw=0.5)
    ax.text(xm, 0.72, f"ISI = {isi[i]:.1f} s", ha="center", va="bottom",
            fontsize=6.2)
    ax.tick_params(labelsize=6.5)


fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(3.4, 2.15), sharex=True,
                               gridspec_kw={"hspace": 0.30})
panel(ax1, driver, CD, "Driver", "driver")
panel(ax2, passenger, CP, "Passenger", "passenger")
ax1.tick_params(axis="x", labelbottom=False)
ax2.set_xticks([0, 3, 6, 9, 12, 15])
ax2.set_xlabel("time (s)", fontsize=7)
fig.subplots_adjust(left=0.06, right=0.985, top=0.98, bottom=0.20)
os.makedirs(FIGS, exist_ok=True)
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(FIGS, f"driver_passenger_taps.{ext}"), dpi=300)
plt.close(fig)
print("wrote eval/figs/isi_examples.pdf/png")
