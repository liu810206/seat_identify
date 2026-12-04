#!/usr/bin/env python3
"""Plot feature ranking stability across window sizes.

For each window size found in unified_pipeline_results.csv, this script extracts
the ranked feature list (by consensus order) and visualizes how each feature's rank
evolves as the window size changes from 1 s to 20 s.

Outputs:
    - feature_ranking_by_window.png
    - feature_ranking_by_window.pdf
"""

import argparse
import ast
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def extract_rankings(csv_path: str) -> pd.DataFrame:
    """Build a DataFrame of feature ranks per window size from pipeline results."""
    df = pd.read_csv(csv_path)

    records = []
    for win_size, group in df.groupby("window_size"):
        # Take the row with the highest k for this window to get the full ranked list
        max_k_row = group.loc[group["k"].idxmax()]
        features = [f.strip() for f in max_k_row["selected_features"].split(",")]
        for rank, feat in enumerate(features, start=1):
            records.append({"window_size": win_size, "feature": feat, "rank": rank})

    return pd.DataFrame(records)


def plot_ranking_heatmap(rank_df: pd.DataFrame, output_stem: str, title: str | None = None) -> None:
    """Plot a heatmap: features (rows) vs window sizes (cols), colored by rank."""
    pivot = rank_df.pivot(index="feature", columns="window_size", values="rank")
    pivot = pivot.reindex(pivot.mean(axis=1).sort_values().index)

    fig, ax = plt.subplots(figsize=(16, max(10, len(pivot) * 0.65)))
    rank_max = int(np.nanmax(pivot.values))
    im = ax.imshow(
        pivot.values,
        aspect="auto",
        cmap="RdYlGn_r",
        vmin=1,
        vmax=rank_max,
    )

    ax.set_xticks(np.arange(len(pivot.columns)))
    ax.set_yticks(np.arange(len(pivot.index)))
    ax.set_xticklabels([f"{w}s" for w in pivot.columns], fontsize=16)
    ax.set_yticklabels(pivot.index, fontsize=16)

    ax.set_xlabel("Window Size", fontsize=20)
    ax.set_ylabel("Feature", fontsize=20)
    ax.set_title(title or "Feature Ranking Across Window Sizes (lower rank = better)", fontsize=22)

    # Annotate cells with rank numbers
    for i in range(len(pivot.index)):
        for j in range(len(pivot.columns)):
            val = pivot.iloc[i, j]
            if not np.isnan(val):
                # White text on dark red, black text otherwise
                color = "white" if val <= rank_max * 0.25 else "black"
                ax.text(j, i, f"{int(val)}", ha="center", va="center", color=color, fontsize=14)

    cbar = fig.colorbar(im, ax=ax, label="Rank (1 = best)")
    cbar.ax.tick_params(labelsize=14)
    cbar.set_label("Rank (1 = best)", fontsize=18)
    plt.tight_layout()

    out_png = f"{output_stem}.png"
    out_pdf = f"{output_stem}.pdf"
    plt.savefig(out_png, dpi=300)
    plt.savefig(out_pdf, bbox_inches="tight")
    plt.close()
    print(f"Saved {out_png} and {out_pdf}")


def main():
    parser = argparse.ArgumentParser(
        description="Plot feature ranking stability across window sizes."
    )
    parser.add_argument(
        "--csv",
        default="results/unified_pipeline_results_20s.csv",
        help="Path to unified_pipeline_results.csv",
    )
    parser.add_argument(
        "--output",
        default="feature_ranking_by_window",
        help="Output file stem without extension",
    )
    parser.add_argument(
        "--title",
        default=None,
        help="Custom plot title",
    )
    args = parser.parse_args()

    rank_df = extract_rankings(args.csv)
    if rank_df.empty:
        print("No ranking data found.")
        return

    plot_ranking_heatmap(rank_df, args.output, args.title)


if __name__ == "__main__":
    main()
