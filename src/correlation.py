#!/usr/bin/env python3
"""Generate an inter-feature Pearson correlation heatmap from the master dataset.

This version uses the current feature column names (avg_vel_mm_s instead of
avg_velocity_mm_s) and produces both PNG and PDF outputs.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def load_and_clean(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"label", "avg_vel_mm_s", "curvature"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Input CSV missing required columns: {sorted(missing)}")

    # Same cleaning used by generate_feature_target_correlation.py
    df_clean = df[(df["avg_vel_mm_s"] > 10) & (df["curvature"] < 3.0)].copy()
    df_clean = df_clean.drop_duplicates().dropna()
    return df_clean


def plot_correlation_matrix(df: pd.DataFrame, output_stem: str, title: str | None = None) -> None:
    feature_cols = [c for c in df.columns if c not in {"label", "user_id", "points_count"}]
    features_only = df[feature_cols]

    corr_matrix = features_only.corr()

    # Mask the upper triangle for clarity
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))

    # Larger figure with bold, readable text
    n = len(feature_cols)
    figsize = max(18, n * 0.75)
    plt.figure(figsize=(figsize, figsize * 0.85))
    sns.heatmap(
        corr_matrix,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        linewidths=0.5,
        square=True,
        cbar_kws={"shrink": 0.75, "label": "Pearson r"},
        annot_kws={"size": 9, "weight": "bold"},
    )
    plt.title(title or "Inter-Feature Pearson Correlation Matrix", fontsize=16, weight="bold", pad=20)
    plt.xticks(rotation=60, ha="right", fontsize=12, weight="bold")
    plt.yticks(rotation=0, fontsize=12, weight="bold")
    plt.tight_layout()

    out_png = f"{output_stem}.png"
    out_pdf = f"{output_stem}.pdf"
    plt.savefig(out_png, dpi=300)
    plt.savefig(out_pdf, bbox_inches="tight")
    plt.close()
    print(f"Saved {out_png} and {out_pdf}")


def main():
    parser = argparse.ArgumentParser(
        description="Generate inter-feature correlation heatmap from master dataset."
    )
    parser.add_argument(
        "--master",
        default="results/master_training_data.csv",
        help="Path to master training CSV",
    )
    parser.add_argument(
        "--output",
        default="feature_correlation_v2",
        help="Output file stem without extension (default: feature_correlation_v2)",
    )
    parser.add_argument(
        "--title",
        default=None,
        help="Custom plot title",
    )
    args = parser.parse_args()

    df_clean = load_and_clean(args.master)
    plot_correlation_matrix(df_clean, args.output, args.title)


if __name__ == "__main__":
    main()
