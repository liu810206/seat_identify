#!/usr/bin/env python3
"""Redraw the "raw event data stream" figure as a schematic (no screenshot).

Layout (single column):
  left, top     ABS_X / ABS_Y position samples at each SYN_REPORT
  left, bottom  event lanes: BTN_TOUCH, ABS_X/Y, SYN_REPORT, TRACKING_ID
  right (span)  screen thumbnail with the actual tap path and a finger
                touching the display at the contact point
"""
import json
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patheffects as pe
from matplotlib.patches import Ellipse, FancyBboxPatch

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EV = os.path.join(BASE, "eval")
FIGS = os.path.join(EV, "figs")
FSESS = json.load(open(os.path.join(BASE, "config", "figure_sessions.json")))
LOG = os.path.join(BASE, "data", "1", FSESS["tap_raw"])
LINE = re.compile(r"^\[\s*([0-9.]+)\]\s+(\w+)\s+(\S+)\s+(\S+)")


def parse(path):
    out = []
    with open(path, errors="ignore") as f:
        for line in f:
            m = LINE.match(line)
            if not m:
                continue
            ts, etype, code, val = m.groups()
            try:
                v = int(val, 16)
            except ValueError:
                v = val
            out.append((float(ts), etype, code, v))
    return out


def pick_stroke(events):
    strokes, cur, down_at = [], None, None
    for e in events:
        ts, etype, code, v = e
        if code == "BTN_TOUCH" and v == "DOWN":
            cur, down_at = [], ts
        elif cur is not None:
            cur.append(e)
            if code == "BTN_TOUCH" and v == "UP":
                dur = ts - down_at
                nsyn = sum(1 for z in cur if z[2] == "SYN_REPORT")
                if 0.06 <= dur <= 0.25 and nsyn >= 4:
                    strokes.append((down_at, cur))
                cur = None
    strokes.sort(key=lambda s: abs((s[1][-1][0] - s[0]) - 0.12))
    return strokes[0] if strokes else None


def draw_screen(ax, xn, yn):
    ax.set_xlim(-0.02, 1.16)
    ax.set_ylim(0, 1.55)
    ax.set_aspect("equal")
    ax.axis("off")

    # display: bezel + panel (16:10)
    x0, y0, w = 0.05, 0.33, 0.90
    h = w * 10 / 16
    ax.add_patch(FancyBboxPatch((x0, y0), w, h,
                                boxstyle="round,pad=0.012,rounding_size=0.03",
                                fc="#3a3a3a", ec="black", lw=0.6, zorder=1))
    ax.add_patch(plt.Rectangle((x0 + 0.02, y0 + 0.02), w - 0.04, h - 0.04,
                               fc="#f4f5f7", ec="none", zorder=2))
    # faint UI hints
    for k in range(1, 4):
        ax.plot([x0 + 0.02, x0 + w - 0.02],
                [y0 + 0.02 + k * (h - 0.04) / 4] * 2,
                color="#dfe3e8", lw=0.5, zorder=2)

    # map touch samples onto the display (y grows downward on the panel)
    px = x0 + 0.02 + (w - 0.04) * np.clip(xn, 0, 1)
    py = y0 + h - 0.02 - (h - 0.04) * np.clip(yn, 0, 1)
    ax.plot(px, py, "-", color="#4477aa", lw=0.9, zorder=3)
    ax.plot(px, py, ".", color="#4477aa", ms=1.6, zorder=3)

    cx, cy = float(np.mean(px)), float(np.mean(py))

    # cursor-style pointing hand, fingertip at the contact point
    ax.text(cx, cy + 0.015, "\u261C", fontsize=24, rotation=-40,
            rotation_mode="anchor", ha="left", va="center",
            color="#fbfbfb", zorder=9,
            path_effects=[pe.withSimplePatchShadow(offset=(0.6, -0.6),
                                                   shadow_rgbFace="0.45",
                                                   alpha=0.25),
                          pe.withStroke(linewidth=0.9, foreground="black")])
    # contact point + ripple
    ax.add_patch(Ellipse((cx, cy), 0.10, 0.030, fc="none", ec="#4477aa",
                         lw=0.8, zorder=4))
    ax.add_patch(Ellipse((cx, cy), 0.035, 0.012, fc="#4477aa", ec="none",
                         zorder=4))
    ax.annotate("finger", xy=(cx - 0.01, cy + 0.005),
                xytext=(0.03, 0.16), fontsize=5.8,
                arrowprops=dict(arrowstyle="->", lw=0.6, color="#444444"),
                color="#444444", zorder=8)


def main():
    os.makedirs(FIGS, exist_ok=True)
    events = parse(LOG)
    down_at, seg = pick_stroke(events)
    up_at = seg[-1][0]
    x = y = None
    samples = []
    for ts, etype, code, v in seg:
        if code == "ABS_X":
            x = v
        elif code == "ABS_Y":
            y = v
        elif code == "SYN_REPORT" and x is not None and y is not None:
            samples.append((ts, x, y))
    t = np.array([(s[0] - down_at) * 1000.0 for s in samples])
    xn = np.array([s[1] / 16383.0 for s in samples])
    yn = np.array([s[2] / 9406.0 for s in samples])
    dur = (up_at - down_at) * 1000.0

    fig = plt.figure(figsize=(3.35, 2.25))
    gs = fig.add_gridspec(2, 2, width_ratios=[3.0, 1.45],
                          height_ratios=[1.35, 1.0], wspace=0.06, hspace=0.34)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[1, 0], sharex=ax1)
    axs = fig.add_subplot(gs[:, 1])

    ax1.plot(t, xn, "-o", ms=2.4, lw=1.0, color="#4477aa", label="ABS_X")
    ax1.plot(t, yn, "-s", ms=2.2, lw=1.0, color="#ee7733", label="ABS_Y")
    ax1.set_ylabel("position (norm.)", fontsize=7)
    ax1.tick_params(labelsize=6)
    ax1.set_ylim(-0.05, 1.02)
    ax1.grid(alpha=0.25, linewidth=0.35)
    ax1.legend(frameon=False, fontsize=6, loc="upper center", ncol=2,
               handlelength=1.2, columnspacing=1.0, borderaxespad=0.1)

    lanes = [("BTN_TOUCH", "#aa3377"), ("ABS_X/Y", "#4477aa"),
             ("SYN_REPORT", "#555555"), ("TRACKING_ID", "#228833")]
    times = {k: [] for k, _ in lanes}
    for ts, etype, code, v in seg:
        tt = (ts - down_at) * 1000.0
        if code == "BTN_TOUCH":
            times["BTN_TOUCH"].append(tt)
        elif code in ("ABS_X", "ABS_Y"):
            times["ABS_X/Y"].append(tt)
        elif code == "SYN_REPORT":
            times["SYN_REPORT"].append(tt)
        elif code == "ABS_MT_TRACKING_ID":
            times["TRACKING_ID"].append(tt)
    for i, (name, color) in enumerate(lanes):
        ax2.eventplot([times[name]], lineoffsets=[3 - i], colors=[color],
                      linewidths=1.1, linelengths=0.55)
        ax2.text(-0.02, 3 - i, name, transform=ax2.get_yaxis_transform(),
                 ha="right", va="center", fontsize=5.8)
    ax2.text(1.5, 3.45, "DOWN", fontsize=5.8, ha="left", va="bottom")
    ax2.text(dur - 1.5, 3.45, "UP", fontsize=5.8, ha="right", va="bottom")
    ax2.set_yticks([])
    ax2.set_ylim(-0.6, 3.8)
    ax2.set_xlim(-1, dur + 2)
    ax2.set_xlabel("time since BTN_TOUCH DOWN (ms)", fontsize=7)
    ax2.tick_params(labelsize=6)
    ax2.grid(axis="x", alpha=0.2, linewidth=0.35)
    for spine in ("left", "right", "top"):
        ax2.spines[spine].set_visible(False)

    for ax in (ax1, ax2):
        ax.axvline(0, color="black", lw=0.8, ls="--")
        ax.axvline(dur, color="black", lw=0.8, ls="--")
    ax1.annotate("", xy=(0, 0.10), xytext=(dur, 0.10),
                 arrowprops=dict(arrowstyle="<->", lw=0.7, color="black"))
    ax1.text(dur / 2, 0.005, f"touch duration {dur:.0f} ms", ha="center",
             va="bottom", fontsize=5.8)

    draw_screen(axs, xn, yn)
    fig.subplots_adjust(left=0.26, right=0.995, top=0.97, bottom=0.16)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIGS, f"tap_raw_data.{ext}"), dpi=300)
    print(f"wrote tap_raw_data.pdf/png (t={down_at:.3f}s, {len(samples)} samples, {dur:.0f} ms)")


if __name__ == "__main__":
    main()
