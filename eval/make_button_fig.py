#!/usr/bin/env python3
"""Per-target touch-position figure (replaces the cartoon).

Extracts every stroke's touch-down point from all recorded logs, clusters the
normalized positions into on-screen targets, and draws paired horizontal box
plots (driver vs passenger) at each target's screen location. The right column
annotates the median passenger-minus-driver shift in normalized x (spaced to
avoid overlap, with leader lines); '*' marks p < 0.05 (Mann-Whitney U).
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch, Rectangle
from scipy.stats import mannwhitneyu
from sklearn.cluster import KMeans

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "eval"))
from loglib import (NATIVE_RANGE, NATIVE_RANGE_Y, extract_strokes,  # noqa: E402
                    parse_events)

EV = os.path.join(BASE, "eval")
FIGS = os.path.join(EV, "figs")
K = 10
CD, CP = "#4477aa", "#ee6677"


def collect():
    meta = pd.read_csv(os.path.join(EV, "sessions_meta.csv"))
    pts = []
    for _, r in meta.iterrows():
        fmt = r["format"]
        nx, ny = NATIVE_RANGE[fmt], NATIVE_RANGE_Y[fmt]
        try:
            strokes = extract_strokes(parse_events(os.path.join(BASE, r["log_path"])))
        except Exception:
            continue
        for s in strokes:
            if not s["points"]:
                continue
            x, y = s["points"][0][1], s["points"][0][2]
            pts.append((x / nx, y / ny, int(r["label"])))
    return pd.DataFrame(pts, columns=["x", "y", "label"])


def main():
    os.makedirs(FIGS, exist_ok=True)
    d = collect()
    d["cluster"] = KMeans(n_clusters=K, random_state=0, n_init=10).fit(
        d[["x", "y"]]).labels_

    stats = []
    for k in range(K):
        g = d[d.cluster == k]
        dx_ = g[g.label == 0]["x"].values
        px_ = g[g.label == 1]["x"].values
        if len(dx_) < 10 or len(px_) < 10:
            continue
        stats.append(dict(cluster=k, cx=g["x"].mean(), cy=g["y"].mean(),
                          n_driver=len(dx_), n_passenger=len(px_),
                          med_driver=float(np.median(dx_)),
                          med_passenger=float(np.median(px_)),
                          delta=float(np.median(px_) - np.median(dx_)),
                          p_value=float(mannwhitneyu(dx_, px_).pvalue)))
    st = pd.DataFrame(stats).sort_values("cx").reset_index(drop=True)
    st.to_csv(os.path.join(EV, "button_cluster_stats.csv"), index=False)
    print(st.round(3).to_string(index=False))

    fig, ax = plt.subplots(figsize=(3.35, 2.75))
    ax.add_patch(Rectangle((0, 0), 1, 1, fc="#f7f7f7", ec="#888888",
                           lw=0.7, zorder=0))
    for _, r in st.iterrows():
        g = d[d.cluster == int(r["cluster"])]
        y = r["cy"]
        pd_, pp_ = y + 0.024, y - 0.024
        if pp_ < 0.012:
            sh = 0.012 - pp_
            pd_, pp_ = pd_ + sh, pp_ + sh
        if pd_ > 0.988:
            sh = pd_ - 0.988
            pd_, pp_ = pd_ - sh, pp_ - sh
        for lab, pos, color in ((0, pd_, CD), (1, pp_, CP)):
            arr = g[g.label == lab]["x"].values
            if len(arr) < 5:
                continue
            q1, med, q3 = np.percentile(arr, [25, 50, 75])
            lo, hi = np.percentile(arr, [10, 90])
            ax.plot([lo, hi], [pos, pos], color=color, lw=1.0, zorder=3,
                    solid_capstyle="butt")
            ax.add_patch(Rectangle((q1, pos - 0.011), q3 - q1, 0.022,
                                   fc=color, ec=color, alpha=0.55, lw=0.6,
                                   zorder=4))
            ax.plot([med, med], [pos - 0.013, pos + 0.013], color="white",
                    lw=1.4, zorder=5)

    # right-hand Delta column, vertically spaced with leader lines
    stl = st.sort_values("cy").reset_index(drop=True)
    lab_y, cur = [], -1.0
    for y in stl["cy"].values:
        cur = max(cur + 0.048, max(y, 0.032))
        lab_y.append(cur)
    if lab_y and lab_y[-1] > 0.985:
        sh = lab_y[-1] - 0.985
        lab_y = [v - sh for v in lab_y]
    for (_, r), ly in zip(stl.iterrows(), lab_y):
        star = "$^{*}$" if r["p_value"] < 0.05 else ""
        ax.plot([1.0, 1.03], [r["cy"], ly], color="#999999", lw=0.4, zorder=2)
        ax.text(1.045, ly, f"{r['delta']:+.3f}{star}", fontsize=5.3,
                va="center", ha="left", color="#333333")

    ax.set_xlim(0, 1.18)
    ax.set_ylim(1.0, 0.0)
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("normalized touch $x$", fontsize=7)
    ax.set_ylabel("normalized touch $y$", fontsize=7)
    ax.tick_params(labelsize=6)
    ax.text(1.09, -0.035, "$\\Delta$ (P$-$D)", fontsize=6, ha="center",
            va="bottom")
    ax.legend(handles=[Patch(fc=CD, alpha=0.6, label="Driver"),
                       Patch(fc=CP, alpha=0.6, label="Passenger")],
              loc="upper center", bbox_to_anchor=(0.42, -0.20), ncol=2,
              frameon=False, fontsize=6.5, handlelength=1.2)
    fig.subplots_adjust(left=0.14, right=0.995, top=0.97, bottom=0.24)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIGS, f"button_positions.{ext}"), dpi=300)
    print("wrote button_positions.pdf/png")


if __name__ == "__main__":
    main()
