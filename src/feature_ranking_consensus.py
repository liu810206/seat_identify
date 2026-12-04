#!/usr/bin/env python3
"""Build a cross-window consensus feature ranking and visualize it.

For each window size in unified_pipeline_results.csv, this script extracts the
ranked feature list (from the row with the highest k). Each window contributes
one vote. Features are then ranked by their average rank across windows.

Outputs:
    - feature_ranking_consensus.csv
    - feature_ranking_consensus.png
    - feature_ranking_consensus.pdf
"""

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def extract_rankings(csv_path: str) -> pd.DataFrame:
    """Extract feature rankings per window size from pipeline results."""
    df = pd.read_csv(csv_path)
    records = []
    for win_size, group in df.groupby("window_size"):
        max_k_row = group.loc[group["k"].idxmax()]
        features = [f.strip() for f in max_k_row["selected_features"].split(",")]
        for rank, feat in enumerate(features, start=1):
            records.append({"window_size": win_size, "feature": feat, "rank": rank})
    return pd.DataFrame(records)


def build_consensus(rank_df: pd.DataFrame) -> pd.DataFrame:
    """Average ranks per feature across window sizes and re-rank."""
    avg = rank_df.groupby("feature")["rank"].mean().reset_index()
    avg = avg.sort_values("rank").reset_index(drop=True)
    avg["consensus_rank"] = np.arange(1, len(avg) + 1)
    return avg


def plot_consensus(consensus: pd.DataFrame, output_stem: str, title: str | None = None) -> None:
    """Plot a horizontal bar chart of consensus feature ranking."""
    fig, ax = plt.subplots(figsize=(12, max(6, len(consensus) * 0.45)))

    y_pos = np.arange(len(consensus))
    colors = plt.cm.RdYlGn_r(np.linspace(0.15, 0.85, len(consensus)))

    bars = ax.barh(
        y_pos,
        consensus["rank"].values,
        color=colors,
        edgecolor="black",
        linewidth=0.5,
    )

    # Add average rank labels
    for bar, rank in zip(bars, consensus["rank"].values):
        ax.text(
            bar.get_width() + 0.1,
            bar.get_y() + bar.get_height() / 2,
            f"{rank:.2f}",
            va="center",
            ha="left",
            fontsize=16,
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(consensus["feature"].values, fontsize=16)
    ax.invert_yaxis()
    ax.set_xlabel("Average Rank Across Window Sizes", fontsize=16)
    ax.set_ylabel("Feature", fontsize=16)
    # ax.set_title(
    #     title or "Consensus Feature Ranking Across Window Sizes",
    #     fontsize=18,
    # )
    ax.tick_params(axis="x", labelsize=14)
    ax.set_xlim(0, consensus["rank"].max() + 1.5)

    plt.tight_layout()
    out_png = f"{output_stem}.png"
    out_pdf = f"{output_stem}.pdf"
    out_csv = f"{output_stem}.csv"
    plt.savefig(out_png, dpi=300)
    plt.savefig(out_pdf, bbox_inches="tight")
    plt.close()
    print(f"Saved {out_png}, {out_pdf}, and {out_csv}")


def main():
    parser = argparse.ArgumentParser(
        description="Build a cross-window consensus feature ranking."
    )
    parser.add_argument(
        "--csv",
        default="results/unified_pipeline_results_20s.csv",
        help="Path to unified_pipeline_results.csv",
    )
    parser.add_argument(
        "--output",
        default="feature_ranking_consensus",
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

    consensus = build_consensus(rank_df)
    consensus.to_csv(f"{args.output}.csv", index=False)
    print("Consensus ranking:")
    print(consensus.to_string(index=False))

    plot_consensus(consensus, args.output, args.title)


if __name__ == "__main__":
    main()
