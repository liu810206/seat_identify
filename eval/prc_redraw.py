#!/usr/bin/env python3
"""Redraw the Precision-Recall figures.

Emits:
  * prc_chart_20s.pdf / prc_chart_5s.pdf  (per-regime, full-size)
  * prc_combined.pdf                     (single-column, two stacked panels)

For each regime, each model family's best staged-pipeline configuration is
retrained on the paper's split (GroupShuffleSplit, rs=84, 80/20 by session)
using the exact pipeline window CSVs.
"""
import argparse
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EV = os.path.join(BASE, "eval")
FIGS = os.path.join(EV, "figs")
TEST_SIZE, RS = 0.2, 84
MODELS = ("RandomForest", "XGBoost", "SVM-RBF", "MLP")
GRID = {
    "RandomForest": {"model": RandomForestClassifier,
                     "fixed": {"class_weight": "balanced", "random_state": RS, "n_jobs": -1}},
    "XGBoost": {"model": XGBClassifier,
                "fixed": {"random_state": RS, "eval_metric": "logloss",
                          "tree_method": "hist", "n_jobs": -1}},
    "SVM-RBF": {"model": SVC,
                "fixed": {"kernel": "rbf", "probability": True,
                          "class_weight": "balanced", "random_state": RS}},
    "MLP": {"model": MLPClassifier,
            "fixed": {"max_iter": 1000, "random_state": RS}},
}
COLORS = {"RandomForest": "#228833", "SVM-RBF": "#4477aa",
          "XGBoost": "#ee7733", "MLP": "#aa3377"}
PRETTY = {"RandomForest": "Random Forest", "SVM-RBF": "SVM-RBF",
          "XGBoost": "XGBoost", "MLP": "MLP"}
REGIMES = [("extended", "results/unified_pipeline_results_20s.csv", "prc_chart_20s",
            "Extended (1--20 s)"),
           ("constrained", "results/unified_pipeline_results_5sec.csv", "prc_chart_5s",
            "Constrained (1--5 s)")]


def load_sweep_data(win_size):
    suffix = f"_win{win_size}.csv"
    frames = []
    for label in ("0", "1"):
        for p in glob.glob(os.path.join(BASE, "data", label, f"*{suffix}")):
            df = pd.read_csv(p)
            if not df.empty:
                frames.append(df)
    return pd.concat(frames, ignore_index=True).dropna().drop_duplicates()


def best_per_model(csv_path):
    df = pd.read_csv(csv_path)
    if "is_ranking_sweep" in df:
        df = df[(df["is_ranking_sweep"] != True) | (df["is_ranking_sweep"].isna())]  # noqa: E712
    df = df.sort_values(["subject_f1", "window_f1"]).groupby("model").tail(1)
    return df.set_index("model")


def compute_curves(csv_path):
    best = best_per_model(csv_path)
    curves = {}
    for model in MODELS:
        if model not in best.index:
            continue
        row = best.loc[model]
        win = float(row["window_size"])
        feats = [f.strip() for f in str(row["selected_features"]).split(",")]
        params = {} if row["best_params"] == "fixed_architecture" else eval(row["best_params"])
        df_all = load_sweep_data(win)
        gss = GroupShuffleSplit(n_splits=1, train_size=1 - TEST_SIZE, random_state=RS)
        tr_i, te_i = next(gss.split(df_all, df_all["label"], groups=df_all["user_id"]))
        tr, te = df_all.iloc[tr_i], df_all.iloc[te_i]
        sc = StandardScaler().fit(tr[feats])
        cfg = GRID[model]
        clf = cfg["model"](**{**cfg["fixed"], **params})
        clf.fit(sc.transform(tr[feats]), tr["label"])
        probs = (clf.predict_proba(sc.transform(te[feats]))[:, 1]
                 if hasattr(clf, "predict_proba")
                 else clf.decision_function(sc.transform(te[feats])))
        prec, rec, _ = precision_recall_curve(te["label"], probs)
        curves[model] = {"rec": rec, "prec": prec,
                         "ap": float(average_precision_score(te["label"], probs)),
                         "win": win, "k": len(feats),
                         "subject_f1": float(row["subject_f1"])}
    return curves


def style_axes(ax, legend_font=6.3):
    ax.set_xlim(0.0, 1.02)
    ax.set_ylim(0.0, 1.03)
    ax.grid(True, alpha=0.25, linewidth=0.4)
    ax.tick_params(labelsize=7)
    ax.legend(loc="lower left", fontsize=legend_font, frameon=False,
              handlelength=1.4, borderaxespad=0.3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default=FIGS)
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    all_curves = {}
    summary = []
    for regime, csv_name, stem, title in REGIMES:
        curves = compute_curves(os.path.join(BASE, csv_name))
        all_curves[regime] = (curves, title)
        # per-regime full-size figure
        fig, ax = plt.subplots(figsize=(3.35, 2.6))
        for model, c in curves.items():
            ax.plot(c["rec"], c["prec"], linewidth=1.4, color=COLORS[model],
                    label=f"{PRETTY[model]} (AP={c['ap']:.3f})")
            summary.append({"regime": regime, "model": model, "window_s": c["win"],
                            "n_features": c["k"], "ap": round(c["ap"], 4),
                            "subject_f1": round(c["subject_f1"], 4)})
        ax.set_xlabel("Recall", fontsize=8)
        ax.set_ylabel("Precision", fontsize=8)
        style_axes(ax)
        fig.tight_layout()
        for ext in ("pdf", "png"):
            fig.savefig(os.path.join(args.outdir, f"{stem}.{ext}"), dpi=300)
        plt.close(fig)
        print(f"{regime}: wrote {stem}.pdf/.png")

    # combined, single-column, two stacked panels
    fig, axes = plt.subplots(2, 1, figsize=(3.35, 3.9), sharex=True)
    for ax, (regime, (curves, title)) in zip(axes, all_curves.items()):
        for model, c in curves.items():
            ax.plot(c["rec"], c["prec"], linewidth=1.3, color=COLORS[model],
                    label=f"{PRETTY[model]} ({c['ap']:.3f})")
        ax.set_title(title, fontsize=8, pad=2)
        ax.set_ylabel("Precision", fontsize=8)
        style_axes(ax, legend_font=6.0)
    axes[1].set_xlabel("Recall", fontsize=8)
    fig.tight_layout(h_pad=0.6)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(args.outdir, f"prc_combined.{ext}"), dpi=300)
    plt.close(fig)
    print("combined: wrote prc_combined.pdf/.png")

    out = pd.DataFrame(summary)
    out.to_csv(os.path.join(EV, "prc_ap_summary.csv"), index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
