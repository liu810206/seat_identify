#!/usr/bin/env python3
"""Generate a bar plot of Pearson correlation coefficients between each
feature and the seat (driver/passenger) target variable.

This script regenerates the master training dataset by merging all current
windowed feature CSVs under data/0/ and data/1/, then computes and
plots the Pearson correlation of each feature with the seat label.

Outputs:
    - feature_target_correlation.png
    - feature_target_correlation.pdf
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import StandardScaler


def build_master_dataset(raw_dir: str, output_master: str | None = None) -> pd.DataFrame:
    """Merge all *_win*.csv files under raw_dir/0 and raw_dir/1 into one DataFrame."""
    raw_path = Path(raw_dir)
    frames = []
    for label in ("0", "1"):
        folder = raw_path / label
        if not folder.exists():
            raise FileNotFoundError(f"Expected folder not found: {folder}")
        for csv_file in sorted(folder.glob("*_win*.csv")):
            df = pd.read_csv(csv_file)
            if "label" not in df.columns:
                df["label"] = int(label)
            frames.append(df)

    if not frames:
        raise ValueError(f"No *_win*.csv files found under {raw_dir}/0 or {raw_dir}/1")

    master = pd.concat(frames, ignore_index=True)
    master = master.drop_duplicates().dropna()

    if output_master:
        master.to_csv(output_master, index=False)
        print(f"Regenerated master dataset: {output_master} ({len(master)} rows)")
    return master


def load_and_clean(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"label", "avg_vel_mm_s", "curvature"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Input CSV missing required columns: {sorted(missing)}")

    # Same cleaning used by correlation.py to avoid skew from invalid samples
    df_clean = df[(df["avg_vel_mm_s"] > 10) & (df["curvature"] < 3.0)].copy()
    df_clean = df_clean.drop_duplicates().dropna()
    return df_clean


def compute_correlations(df: pd.DataFrame) -> pd.Series:
    feature_cols = [c for c in df.columns if c not in {"label", "user_id", "points_count"}]
    X = df[feature_cols]
    y = df["label"]
    corrs = X.corrwith(y).sort_values(key=lambda s: s.abs(), ascending=False)
    return corrs


def plot_correlations(corrs: pd.Series, output_stem: str, title: str | None = None) -> None:
    plt.figure(figsize=(10, 8))
    y_pos = np.arange(len(corrs))
    colors = ["#d62728" if v > 0 else "#1f77b4" for v in corrs.values]

    plt.barh(y_pos, corrs.values, color=colors)
    plt.yticks(y_pos, corrs.index)
    plt.axvline(0, color="black", linewidth=0.8)
    plt.xlabel("Pearson Correlation with Seat Label")
    plt.ylabel("Feature")
    plt.title(title or "Feature-to-Target Pearson Correlation (Driver=0, Passenger=1)")
    plt.gca().invert_yaxis()
    plt.tight_layout()

    out_png = f"{output_stem}.png"
    out_pdf = f"{output_stem}.pdf"
    plt.savefig(out_png, dpi=300)
    plt.savefig(out_pdf)
    plt.close()
    print(f"Saved {out_png} and {out_pdf}")


def save_correlation_values(corrs: pd.Series, output_stem: str) -> None:
    """Export raw Pearson correlation coefficients to a CSV file."""
    out_csv = f"{output_stem}_values.csv"
    corrs.to_csv(out_csv, header=["pearson_r"])
    print(f"Saved {out_csv}")


def compute_lda_coefficients(df: pd.DataFrame) -> pd.Series:
    """Compute absolute LDA coefficients for each feature vs. the seat label."""
    feature_cols = [c for c in df.columns if c not in {"label", "user_id", "points_count"}]
    X = df[feature_cols].values
    y = df["label"].values

    scaler = StandardScaler()
    X_s = scaler.fit_transform(X)

    lda = LinearDiscriminantAnalysis()
    lda.fit(X_s, y)
    coeffs = np.abs(lda.coef_[0])
    return pd.Series(coeffs, index=feature_cols).sort_values(ascending=True)


def plot_lda_coefficients(coeffs: pd.Series, output_stem: str, title: str | None = None) -> None:
    plt.figure(figsize=(10, 8))
    y_pos = np.arange(len(coeffs))
    colors = ["#d62728" if v > 0 else "#1f77b4" for v in coeffs.values]

    plt.barh(y_pos, coeffs.values, color=colors)
    plt.yticks(y_pos, coeffs.index)
    plt.axvline(0, color="black", linewidth=0.8)
    plt.xlabel("Absolute LDA Coefficient")
    plt.ylabel("Feature")
    plt.title(title or "Feature LDA Coefficients (Driver=0, Passenger=1)")
    plt.gca().invert_yaxis()
    plt.tight_layout()

    out_png = f"{output_stem}_lda.png"
    out_pdf = f"{output_stem}_lda.pdf"
    plt.savefig(out_png, dpi=300)
    plt.savefig(out_pdf)
    plt.close()
    print(f"Saved {out_png} and {out_pdf}")


def main():
    parser = argparse.ArgumentParser(
        description="Generate feature-to-target Pearson correlation bar plot."
    )
    parser.add_argument(
        "--raw-dir", default="data",
        help="Directory containing 0/ and 1/ subfolders with windowed CSVs"
    )
    parser.add_argument(
        "--master", default="results/master_training_data.csv",
        help="Path to write/read the regenerated master CSV"
    )
    parser.add_argument(
        "--regenerate-master", action="store_true", default=True,
        help="Regenerate master_training_data.csv from windowed CSVs (default: True)"
    )
    parser.add_argument(
        "--no-regenerate-master", action="store_false", dest="regenerate_master",
        help="Use existing master CSV instead of regenerating it"
    )
    parser.add_argument(
        "--output", default="feature_target_correlation",
        help="Output file stem without extension (default: feature_target_correlation)"
    )
    parser.add_argument(
        "--title", default=None,
        help="Custom plot title"
    )
    args = parser.parse_args()

    if args.regenerate_master:
        df = build_master_dataset(args.raw_dir, args.master)
    else:
        df = load_and_clean(args.master)

    df_clean = load_and_clean(args.master)
    corrs = compute_correlations(df_clean)
    print("Pearson correlations with seat label:")
    print(corrs.to_string())

    plot_correlations(corrs, args.output, args.title)
    save_correlation_values(corrs, args.output)

    lda_coeffs = compute_lda_coefficients(df_clean)
    print("\nAbsolute LDA coefficients:")
    print(lda_coeffs.to_string())

    plot_lda_coefficients(lda_coeffs, args.output, args.title)


if __name__ == "__main__":
    main()
