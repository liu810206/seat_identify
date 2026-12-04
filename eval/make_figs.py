#!/usr/bin/env python3
"""Paper figures for the baseline ladder / anatomy / TTI (column-sized)."""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from loglib import NATIVE_RANGE, NATIVE_RANGE_Y, extract_strokes, parse_events  # noqa: E402

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EV = os.path.join(BASE, "eval")
FIGS = os.path.join(EV, "figs")
RS = 84
WKEY = "1.0"


def main():
    os.makedirs(FIGS, exist_ok=True)
    meta = pd.read_csv(os.path.join(EV, "sessions_meta.csv"))
    win = pd.read_csv(os.path.join(EV, "anatomy_windows.csv"))
    tti = pd.read_csv(os.path.join(EV, "tti_sessions.csv"))
    stats = json.load(open(os.path.join(EV, "anatomy_stats.json")))
    delta = stats["delta"]

    # ---------- fig 1: per-format overlap histograms (test windows) ----------
    fig, axes = plt.subplots(2, 1, figsize=(3.35, 3.5), sharex=True)
    for ax, fmt, title in zip(axes, ["old_hmtech", "new_elecrow"],
                              ["HMTech 10''", "ELECROW 10.1''"]):
        g = win[win["format"] == fmt]
        ax.hist(g.loc[g.label == 1, "mean_x_norm"], bins=22, range=(0, 1),
                alpha=0.45, label="Passenger", color="#ee6677", hatch="///",
                edgecolor="white", linewidth=0.3)
        ax.hist(g.loc[g.label == 0, "mean_x_norm"], bins=22, range=(0, 1),
                alpha=0.30, label="Driver", color="#4477aa",
                histtype="stepfilled", edgecolor="#4477aa", linewidth=1.4)
        ax.axvline(delta, color="black", linestyle="--", linewidth=1.0)
        ax.set_title(title, fontsize=8, pad=2)
        ax.tick_params(labelsize=7)
        ax.set_ylabel("windows", fontsize=8)
    axes[1].set_xlabel("normalized mean $x$ position", fontsize=8)
    axes[0].legend(frameon=False, fontsize=7, loc="upper right")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIGS, f"baseline_overlap.{ext}"), dpi=200)
    plt.close(fig)

    # ---------- fig 2: case-study traces ----------
    fs = json.load(open(os.path.join(BASE, "config", "figure_sessions.json")))
    cases = {fs["case_passenger"]: ("Passenger: reaches across", 0),
             fs["case_driver"]: ("Driver: right-side reaches", 1)}
    fig, axes = plt.subplots(2, 1, figsize=(3.35, 2.9), sharex=False)
    for ax, (uid, (title, _)) in zip(axes, cases.items()):
        r = meta[meta.user_id == uid].iloc[0]
        fmt = r["format"]
        strokes = extract_strokes(parse_events(os.path.join(BASE, r["log_path"])))
        nx, ny = NATIVE_RANGE[fmt], NATIVE_RANGE_Y[fmt]
        t00 = strokes[0]["t0"]
        for s in strokes:
            ts = [p[0] - t00 for p in s["points"]]
            xs = [p[1] / nx for p in s["points"]]
            ys = [p[2] / ny for p in s["points"]]
            ax.scatter(xs, ts, s=2.5, c=ys, cmap="viridis", alpha=0.7,
                       linewidths=0, rasterized=True)
        ax.axvline(delta, color="black", linestyle="--", linewidth=1.0)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, strokes[-1]["t1"] - t00 + 1)
        scr = "ELECROW" if fmt == "new_elecrow" else "HMTech"
        ax.set_title(f"{title} ({scr})", fontsize=8, pad=2)
        ax.tick_params(labelsize=7)
        ax.set_ylabel("time in session (s)", fontsize=8)
    for a in axes:
        a.set_xlabel("normalized $x$ position", fontsize=8)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIGS, f"baseline_cases.{ext}"), dpi=200)
    plt.close(fig)

    # ---------- fig 3: TTI curves ----------
    rungs = ["B0a_abs_mm", "B0b_normX", "B1_stump", "B2_RF"]
    labels = {"B0a_abs_mm": "Naive spatial", "B0b_normX": "Spatial (norm.)",
              "B1_stump": "Cadence stump", "B2_RF": "RandomForest"}
    colors = {"B0a_abs_mm": "#888888", "B0b_normX": "#4477aa",
              "B1_stump": "#ee6677", "B2_RF": "#228833"}
    fig, axes = plt.subplots(2, 1, figsize=(3.35, 3.7))
    ax = axes[0]
    ts_at = [1, 2, 3, 5, 10]
    for rung in rungs:
        g = tti[tti.rung == rung]
        xs, ys = [], []
        for t in ts_at:
            v = g[g[f"predAt{t}"].notna()]
            if len(v):
                xs.append(t)
                ys.append(float((v[f"predAt{t}"] == v["label"]).mean()))
        ax.plot(xs, ys, "o-", markersize=3, linewidth=1.3, color=colors[rung],
                label=labels[rung])
    ax.set_ylabel("accuracy", fontsize=8)
    ax.set_xticks(ts_at)
    ax.tick_params(labelsize=7)
    ax.set_ylim(0.3, 1.02)
    handles, labs = ax.get_legend_handles_labels()
    ax.set_title("(a) accuracy vs. observation budget", fontsize=8, pad=2)

    ax = axes[1]
    for rung in rungs:
        g = tti[(tti.rung == rung) & (tti.decl_correct == True)]  # noqa: E712
        if len(g):
            v = np.sort(g["decl_t"].values)
            ax.plot(v, np.arange(1, len(v) + 1) / len(v), linewidth=1.3,
                    color=colors[rung], label=labels[rung])
    ax.set_xlabel("stable declaration time (s)", fontsize=8)
    ax.set_ylabel("CDF", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.set_xlim(0, 20)
    ax.set_title("(b) time-to-identify (correct declarations)", fontsize=8, pad=2)
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.30)
    fig.legend(handles, labs, loc="lower center", ncol=2, frameon=False,
               fontsize=6.4, columnspacing=1.6, handlelength=1.3,
               handletextpad=0.5, bbox_to_anchor=(0.5, 0.0))
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIGS, f"tti_curves.{ext}"), dpi=200)
    plt.close(fig)
    print("figures written:", os.listdir(FIGS))


if __name__ == "__main__":
    main()
