#!/usr/bin/env python3
"""Phase A': failure anatomy of the spatial midpoint baseline.

- Recomputes the tuned normalized-X midpoint (delta) on the same split as
  Phase A (GroupShuffleSplit, rs=84).
- Quantifies exactly where it fails: passenger windows reaching into the
  driver-side half (normX < delta) and driver windows displaced toward the
  passenger half (normX > delta), overall and per format.
- Renders:
    eval/figs/fig_anatomy_hist.pdf|png  per-format overlap histograms
    eval/figs/fig_case_<session>.pdf|png touch-trace case studies
- Writes eval/anatomy_windows.csv (per-window test-side audit) and prints a summary.
"""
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

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from a_ladder import tune_threshold  # noqa: E402

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EV = os.path.join(BASE, "eval")
FIGS = os.path.join(EV, "figs")
WKEY = "1.0"
RS, TEST_SIZE = 84, 0.2


def load_all():
    import a_ladder as AL
    d = AL.load_windows()
    from sklearn.model_selection import GroupShuffleSplit
    gss = GroupShuffleSplit(n_splits=1, train_size=1 - TEST_SIZE, random_state=RS)
    tr_i, te_i = next(gss.split(d, d["label"], groups=d["user_id"]))
    d["_split"] = "test"
    d.iloc[tr_i, d.columns.get_loc("_split")] = "train"
    return d


def main():
    os.makedirs(FIGS, exist_ok=True)
    d = load_all()
    tr = d[d["_split"] == "train"]
    te = d[d["_split"] == "test"]
    delta, direct, _ = tune_threshold(tr["mean_x_norm"].values, tr["label"].values,
                                      0.30, 0.70, 0.02)
    assert direct == ">"
    print(f"tuned delta={delta:.2f}")

    d["pred_mid"] = (d["mean_x_norm"] > delta).astype(int)
    d["mid_err"] = d["pred_mid"] != d["label"]

    te2 = d[d["_split"] == "test"].copy()
    te2["err"] = te2["mid_err"]
    fn = te2[(te2["label"] == 1) & te2["err"]]    # passenger -> called driver
    fp = te2[(te2["label"] == 0) & te2["err"]]    # driver -> called passenger
    stats = {
        "delta": round(float(delta), 3),
        "n_windows_test": int(len(te2)),
        "midpoint_win_acc_test": round(float((~te2["err"]).mean()), 4),
        "passenger_test_windows": int((te2["label"] == 1).sum()),
        "passenger_windows_left_of_delta_pct": round(float((te2.loc[te2.label == 1, "mean_x_norm"] < delta).mean() * 100), 2),
        "passenger_missed_pct": round(float(len(fn) / max(1, (te2["label"] == 1).sum()) * 100), 2),
        "driver_test_windows": int((te2["label"] == 0).sum()),
        "driver_windows_right_of_delta_pct": round(float((te2.loc[te2.label == 0, "mean_x_norm"] > delta).mean() * 100), 2),
        "driver_false_alarm_pct": round(float(len(fp) / max(1, (te2["label"] == 0).sum()) * 100), 2),
        "missed_counts_by_format": {k: int(v) for k, v in
                                    fn.groupby("format").size().items()},
        "false_counts_by_format": {k: int(v) for k, v in
                                   fp.groupby("format").size().items()},
    }
    with open(os.path.join(EV, "anatomy_stats.json"), "w") as f:
        json.dump(stats, f, indent=1)
    te2[["user_id", "label", "format", "mean_x_norm", "start_x_norm", "end_x_norm",
         "pred_mid", "err"]].to_csv(os.path.join(EV, "anatomy_windows.csv"), index=False)
    print(json.dumps(stats, indent=1))

    # ---- per-format overlap histograms ----
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.5), sharey=True)
    for ax, fmt, title in zip(axes, ["old_hmtech", "new_elecrow"],
                              ["HMTech (14-bit, mm-true)", "ELECROW (1280x800 px)"]):
        g = d[d["format"] == fmt]
        for lab, labn, color, hatch in ((0, "Driver", "#4477aa", ""),
                                        (1, "Passenger", "#ee6677", "//")):
            v = g.loc[g.label == lab, "mean_x_norm"]
            ax.hist(v, bins=30, range=(0, 1), alpha=0.65, label=labn,
                    color=color, hatch=hatch, edgecolor="white", linewidth=0.3)
        ax.axvline(delta, color="black", linestyle="--", linewidth=1.2)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("normalized mean $x$ position")
    axes[0].set_ylabel("windows")
    axes[1].legend(frameon=False, fontsize=8)
    fig.suptitle(f"Overlap of touch-position distributions (midpoint $\\delta$={delta:.2f})",
                 fontsize=10)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIGS, f"fig_anatomy_hist.{ext}"), dpi=200)
    plt.close(fig)

    # ---- case-study sessions: worst passenger reach + worst driver displacement ----
    errs = te2[te2["err"]]
    if len(errs):
        cand_p = errs[errs.label == 1].groupby("user_id").agg(
            n=("err", "size"), mx=("mean_x_norm", "mean"), fmt=("format", "first"))
        cand_d = errs[errs.label == 0].groupby("user_id").agg(
            n=("err", "size"), mx=("mean_x_norm", "mean"), fmt=("format", "first"))
        worst_p = cand_p.sort_values("mx").head(1)
        worst_d = cand_d.sort_values("mx", ascending=False).head(1)
        meta = pd.read_csv(os.path.join(EV, "sessions_meta.csv"))
        cases = []
        for labtype, row in (("passenger", worst_p), ("driver", worst_d)):
            for uid, r in row.iterrows():
                lp = meta.loc[meta.user_id == uid, "log_path"].iloc[0]
                cases.append((labtype, uid, r["fmt"], os.path.join(BASE, lp)))
        for labtype, uid, fmt, path in cases:
            events = parse_events(path)
            strokes = extract_strokes(events)
            nx = NATIVE_RANGE[fmt]
            ny = NATIVE_RANGE_Y[fmt]
            fig, ax = plt.subplots(figsize=(6.8, 1.9))
            for s in strokes:
                ts = [p[0] - strokes[0]["t0"] for p in s["points"]]
                xs = [p[1] / nx for p in s["points"]]
                ax.plot(ts, xs, ".", markersize=1.4, alpha=0.5)
            ax.axhline(delta, color="black", linestyle="--", linewidth=1.0)
            t_end = events[-1][0] - strokes[0]["t0"]
            ax.set_xlim(0, t_end)
            ax.set_ylim(0, 1)
            ax.invert_yaxis()  # left side on top? keep natural: left=0 bottom
            ax.set_xlabel("time in session (s)")
            ax.set_ylabel("normalized $x$")
            ax.set_title(f"{labtype} case: {uid} ({fmt}, {len(strokes)} strokes)",
                         fontsize=9)
            fig.tight_layout()
            for ext in ("pdf", "png"):
                fig.savefig(os.path.join(FIGS, f"fig_case_{uid}.{ext}"), dpi=200)
            plt.close(fig)
            print(f"case figure written for {uid}")


if __name__ == "__main__":
    main()
