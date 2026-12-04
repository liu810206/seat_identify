#!/usr/bin/env python3
"""Plot mean (x, y) touch positions on a square screen-sized canvas.

Reads every *_win*.csv under data/, extracts the mean_x_mm and mean_y_mm
columns, and overlays them as a 2D density/scatter plot on a square canvas. The
x-axis spans the full screen width (max mean_x_mm) and the y-axis spans the
full screen height (max mean_y_mm), with the canvas made square for equal
visual scaling.

Outputs:
    - touch_positions_xy.png
    - touch_positions_xy.pdf
"""

import argparse
import glob
import os
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _screen_map(base_dir):
    root = os.path.dirname(os.path.abspath(base_dir))
    p = os.path.join(root, "config", "sessions.csv")
    if not os.path.exists(p):
        return None
    table = pd.read_csv(p)
    return dict(zip(table["session_id"],
                    table["screen"].map({"old_hmtech": "old", "new_elecrow": "new"})))


def load_xy_positions_by_label(
    base_dir: str,
    point_type: str = "mean",
    data_format: str | None = None,
    normalize: bool = False,
) -> dict:
    """Load (x_mm, y_mm) pairs from window CSV files, split by label.

    point_type can be 'start', 'mean', or 'end'.
    data_format can be 'old' (no MMDD_ prefix), 'new' (MMDD_ prefix), or None (all).
    If normalize=True, positions are scaled to [0, 1] within each format so
    different screen resolutions can be compared on the same plot.
    """
    label_names = {"0": "Driver", "1": "Passenger"}
    data = {name: {"x": [], "y": []} for name in label_names.values()}

    x_col = f"{point_type}_x_mm"
    y_col = f"{point_type}_y_mm"

    fmap = _screen_map(base_dir)
    for label, name in label_names.items():
        pattern = os.path.join(base_dir, label, f"*_win*.csv")
        files = glob.glob(pattern)
        for path in files:
            stem = os.path.basename(path).replace("_win", " ").split()[0]
            if data_format in ("old", "new"):
                fmt = fmap.get(stem) if fmap else ("new" if re.match(r"^E_", stem) else "old")
                if fmt != data_format:
                    continue
            try:
                df = pd.read_csv(path)
                if x_col in df.columns and y_col in df.columns:
                    data[name]["x"].extend(df[x_col].dropna().tolist())
                    data[name]["y"].extend(df[y_col].dropna().tolist())
            except Exception:
                continue

    if not any(data[name]["x"] for name in data):
        raise ValueError(f"Columns '{x_col}' and/or '{y_col}' not found in any matching file.")

    result = {
        name: {"x": np.asarray(v["x"], dtype=float), "y": np.asarray(v["y"], dtype=float)}
        for name, v in data.items()
    }

    if normalize:
        all_x = np.concatenate([v["x"] for v in result.values()])
        all_y = np.concatenate([v["y"] for v in result.values()])
        x_min, x_max = all_x.min(), all_x.max()
        y_min, y_max = all_y.min(), all_y.max()
        # Preserve the original x/y aspect ratio by scaling with the same factor
        data_min = min(x_min, y_min)
        data_max = max(x_max, y_max)
        for v in result.values():
            v["x"] = (v["x"] - data_min) / (data_max - data_min) if data_max != data_min else v["x"]
            v["y"] = (v["y"] - data_min) / (data_max - data_min) if data_max != data_min else v["y"]

    return result


def _plot_single_panel(ax, data: dict, point_type: str, x_max: float, y_max: float, normalized: bool = False) -> None:
    """Plot one (x, y) touch-position panel."""
    colors = {"Driver": "dodgerblue", "Passenger": "orangered"}
    alphas = {"Driver": 0.25, "Passenger": 0.25}
    sizes = {"Driver": 4, "Passenger": 4}

    # Plot Passenger first so Driver can be seen on top if overlapping
    for role in ["Passenger", "Driver"]:
        vals = data[role]
        n = len(vals["x"])
        idx = np.random.choice(n, size=min(n, 8000), replace=False) if n > 8000 else np.arange(n)
        ax.scatter(
            vals["x"][idx],
            vals["y"][idx],
            s=sizes[role],
            c=colors[role],
            alpha=alphas[role],
            edgecolors="none",
            label=f"{role} (n={len(vals['x']):,})",
        )

    driver_mean_x = data["Driver"]["x"].mean()
    passenger_mean_x = data["Passenger"]["x"].mean()
    unit = "norm" if normalized else "mm"

    ax.axvline(
        driver_mean_x,
        color=colors["Driver"],
        linestyle=":",
        linewidth=2,
        label=f"Driver mean_x = {driver_mean_x:.3f} {unit}",
    )
    ax.axvline(
        passenger_mean_x,
        color=colors["Passenger"],
        linestyle=":",
        linewidth=2,
        label=f"Passenger mean_x = {passenger_mean_x:.3f} {unit}",
    )

    ax.set_xlim(0, x_max)
    ax.set_ylim(0, y_max)
    ax.set_aspect("equal")
    xlabel = f"{point_type}_x (normalized)" if normalized else f"{point_type}_x_mm (mm)"
    ylabel = f"{point_type}_y (normalized)" if normalized else f"{point_type}_y_mm (mm)"
    ax.set_xlabel(xlabel, fontsize=12, weight="bold")
    ax.set_ylabel(ylabel, fontsize=12, weight="bold")
    title_suffix = " (Normalized)" if normalized else ""
    #ax.set_title(f"{point_type.capitalize()} Touch Position{title_suffix}", fontsize=14, weight="bold")
    ax.legend(loc="upper right", fontsize=9)


def plot_xy_positions_by_label(
    data: dict,
    output_stem: str,
    point_type: str = "mean",
    data_format: str | None = None,
    normalized: bool = False,
) -> None:
    """Plot (x, y) touch positions for Driver vs Passenger on a touchscreen-ratio canvas."""
    all_x = np.concatenate([v["x"] for v in data.values()])
    all_y = np.concatenate([v["y"] for v in data.values()])
    x_max = all_x.max()
    y_max = all_y.max()

    fig_width = 12
    fig_height = fig_width * (y_max / x_max) if x_max > 0 else 12

    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    _plot_single_panel(ax, data, point_type, x_max, y_max, normalized)

    suffix = f"_{data_format}" if data_format else ""
    suffix += "_norm" if normalized else ""
    plt.tight_layout()
    out_png = f"{output_stem}{suffix}.png"
    out_pdf = f"{output_stem}{suffix}.pdf"
    plt.savefig(out_png, dpi=300)
    plt.savefig(out_pdf, bbox_inches="tight")
    plt.close()
    print(f"Saved {out_png} and {out_pdf}")


def plot_both_formats_overlay(
    base_dir: str,
    output_stem: str,
    point_type: str = "mean",
    normalized: bool = False,
) -> None:
    """Overlay old-format and new-format touch positions in one plot.

    Each format is normalized independently (if requested) so different
    screen resolutions can be compared on the same axes.  Driver and Passenger
    are not split by format; instead, both formats are combined into a single
    Driver and Passenger cloud.
    """
    old_data = load_xy_positions_by_label(base_dir, point_type, "old", normalized)
    new_data = load_xy_positions_by_label(base_dir, point_type, "new", normalized)

    combined = {
        "Driver": {
            "x": np.concatenate([old_data["Driver"]["x"], new_data["Driver"]["x"]]),
            "y": np.concatenate([old_data["Driver"]["y"], new_data["Driver"]["y"]]),
        },
        "Passenger": {
            "x": np.concatenate([old_data["Passenger"]["x"], new_data["Passenger"]["x"]]),
            "y": np.concatenate([old_data["Passenger"]["y"], new_data["Passenger"]["y"]]),
        },
    }

    all_x = np.concatenate([v["x"] for v in combined.values()])
    all_y = np.concatenate([v["y"] for v in combined.values()])
    x_max = all_x.max()
    y_max = all_y.max()

    fig, ax = plt.subplots(figsize=(12, 12))

    colors = {"Driver": "dodgerblue", "Passenger": "orangered"}
    alphas = {"Driver": 0.25, "Passenger": 0.25}
    sizes = {"Driver": 4, "Passenger": 4}
    legend_sizes = {"Driver": 50, "Passenger": 50}

    for role in ["Passenger", "Driver"]:
        vals = combined[role]
        n = len(vals["x"])
        idx = np.random.choice(n, size=min(n, 8000), replace=False) if n > 8000 else np.arange(n)
        ax.scatter(
            vals["x"][idx],
            vals["y"][idx],
            s=sizes[role],
            c=colors[role],
            alpha=alphas[role],
            edgecolors="none",
        )

    # Add larger scatter points for legend markers only
    for role in ["Driver", "Passenger"]:
        ax.scatter(
            [], [],
            s=legend_sizes[role],
            c=colors[role],
            alpha=1.0,
            edgecolors="none",
            label=f"{role} (n={len(combined[role]['x']):,})",
        )

    driver_mean_x = combined["Driver"]["x"].mean()
    passenger_mean_x = combined["Passenger"]["x"].mean()

    ax.axvline(
        driver_mean_x,
        color=colors["Driver"],
        linestyle=":",
        linewidth=2,
        label=f"Driver mean_x = {driver_mean_x:.3f}",
    )
    ax.axvline(
        passenger_mean_x,
        color=colors["Passenger"],
        linestyle=":",
        linewidth=2,
        label=f"Passenger mean_x = {passenger_mean_x:.3f}",
    )

    ax.set_xlim(0, x_max)
    ax.set_ylim(0, y_max)
    ax.set_aspect("equal")
    unit = "normalized" if normalized else "mm"
    ax.set_xlabel(f"{point_type}_x ({unit})", fontsize=14, weight="bold")
    ax.set_ylabel(f"{point_type}_y ({unit})", fontsize=14, weight="bold")
    title_suffix = " (Normalized)" if normalized else ""
    #ax.set_title(f"{point_type.capitalize()} Touch Position: Combined Old + New Format{title_suffix}", fontsize=14, weight="bold")
    ax.legend(loc="upper right", fontsize=14)

    suffix = "_norm" if normalized else ""
    plt.tight_layout()
    out_png = f"{output_stem}_both{suffix}.png"
    out_pdf = f"{output_stem}_both{suffix}.pdf"
    plt.savefig(out_png, dpi=300)
    plt.savefig(out_pdf, bbox_inches="tight")
    plt.close()
    print(f"Saved {out_png} and {out_pdf}")


def plot_all_xy_positions(
    base_dir: str,
    output_stem: str,
    data_format: str | None = None,
    normalized: bool = False,
) -> None:
    """Plot start, mean, and end touch positions in one figure with three subplots."""
    point_types = ["start", "mean", "end"]
    datasets = {pt: load_xy_positions_by_label(base_dir, pt, data_format, normalized) for pt in point_types}

    all_x = np.concatenate([v["x"] for ds in datasets.values() for v in ds.values()])
    all_y = np.concatenate([v["y"] for ds in datasets.values() for v in ds.values()])
    x_max = all_x.max()
    y_max = all_y.max()

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    for ax, pt in zip(axes, point_types):
        _plot_single_panel(ax, datasets[pt], pt, x_max, y_max, normalized)

    suffix = f"_{data_format}" if data_format else ""
    suffix += "_norm" if normalized else ""
    plt.tight_layout()
    out_png = f"{output_stem}{suffix}_all.png"
    out_pdf = f"{output_stem}{suffix}_all.pdf"
    plt.savefig(out_png, dpi=300)
    plt.savefig(out_pdf, bbox_inches="tight")
    plt.close()
    print(f"Saved {out_png} and {out_pdf}")



def _heat_hist(vals, x_max, y_max, bins_x, bins_y):
    h, xe, ye = np.histogram2d(vals["x"], vals["y"], bins=[bins_x, bins_y],
                               range=[[0, x_max], [0, y_max]])
    return h.T, xe, ye


def _draw_heatmap_panel(ax, h, xe, ye, vals, title, vmax, cmap, unit):
    from matplotlib.colors import LogNorm
    m = ax.pcolormesh(xe, ye, h, cmap=cmap,
                      norm=LogNorm(vmin=1, vmax=max(1.0, vmax)),
                      shading="auto", rasterized=True)
    ax.set_xlim(xe[0], xe[-1])
    ax.set_ylim(ye[0], ye[-1])
    ax.set_aspect("equal")
    mx = vals["x"].mean()
    ax.axvline(mx, color="white", linestyle=":", linewidth=1.6)
    ax.set_title(f"{title}: n={len(vals['x']):,} windows, mean x={mx:.2f}",
                 fontsize=8, pad=3)
    ax.set_xlabel("mean x (normalized)" if unit == "norm" else "mean x (mm)",
                  fontsize=8)
    ax.set_ylabel("mean y (normalized)" if unit == "norm" else "mean y (mm)",
                  fontsize=8)
    ax.tick_params(labelsize=7)
    return m


def _plot_heatmap(data, output_stem, point_type, data_format, normalized):
    all_x = np.concatenate([v["x"] for v in data.values()])
    all_y = np.concatenate([v["y"] for v in data.values()])
    x_max = 1.0 if normalized else float(all_x.max())
    y_max = float(all_y.max()) if normalized else float(all_y.max())
    unit = "norm" if normalized else "mm"
    bins_x = 60
    bins_y = max(12, int(round(bins_x * y_max / x_max)))

    hists = {role: _heat_hist(data[role], x_max, y_max, bins_x, bins_y)
             for role in ("Driver", "Passenger")}
    vmax = max(hists[r][0].max() for r in hists)

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7), sharey=True)
    mappable = None
    for ax, role in zip(axes, ("Driver", "Passenger")):
        h, xe, ye = hists[role]
        mappable = _draw_heatmap_panel(ax, h, xe, ye, data[role], role,
                                       vmax, "viridis", unit)
    cb = fig.colorbar(mappable, ax=axes, fraction=0.03, pad=0.02, shrink=0.78)
    cb.set_label("windows per cell (log scale)", fontsize=7)
    cb.ax.tick_params(labelsize=6)

    suffix = f"_{data_format}" if data_format else ""
    suffix += "_norm" if normalized else ""
    out_png = f"{output_stem}{suffix}.png"
    out_pdf = f"{output_stem}{suffix}.pdf"
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_png} and {out_pdf}")


def plot_both_formats_heatmap(base_dir, output_stem, point_type="mean",
                              normalized=False):
    """Heatmaps of combined old/new-format touch positions, driver vs passenger."""
    old_data = load_xy_positions_by_label(base_dir, point_type, "old", normalized)
    new_data = load_xy_positions_by_label(base_dir, point_type, "new", normalized)
    combined = {
        role: {"x": np.concatenate([old_data[role]["x"], new_data[role]["x"]]),
               "y": np.concatenate([old_data[role]["y"], new_data[role]["y"]])}
        for role in ("Driver", "Passenger")
    }
    _plot_heatmap(combined, output_stem, point_type, "both", normalized)



def _plot_heatmap_merged(data, output_stem, point_type, data_format, normalized):
    """Single-panel overlay: driver density in blue, passenger density in red.

    The blue layer is drawn opaque on a white background; the red layer is
    overlaid with an alpha ramp (log-scaled), so regions used by both roles
    blend toward purple while single-role regions stay blue or red."""
    from matplotlib.colors import LogNorm
    from matplotlib.patches import Patch

    all_x = np.concatenate([v["x"] for v in data.values()])
    all_y = np.concatenate([v["y"] for v in data.values()])
    x_max = 1.0 if normalized else float(all_x.max())
    y_max = float(all_y.max())
    bins_x = 70
    bins_y = max(14, int(round(bins_x * y_max / x_max)))

    def hist(vals):
        h, xe, ye = np.histogram2d(vals["x"], vals["y"], bins=[bins_x, bins_y],
                                   range=[[0, x_max], [0, y_max]])
        return h.astype(float).T, xe, ye

    hd, xe, ye = hist(data["Driver"])
    hp, _, _ = hist(data["Passenger"])
    extent = [xe[0], xe[-1], ye[0], ye[-1]]

    fig, ax = plt.subplots(figsize=(3.5, 2.45))
    ax.imshow(hd, origin="lower", extent=extent, aspect="equal",
              cmap="Blues", interpolation="nearest",
              norm=LogNorm(vmin=1, vmax=max(1.0, hd.max())))

    norm_p = LogNorm(vmin=1, vmax=max(1.0, hp.max()))
    rgba = plt.get_cmap("Reds")(norm_p(np.ma.masked_less(hp, 1)).filled(1))
    alpha = np.where(hp > 0, 0.55 * np.log1p(hp) / np.log1p(max(1.0, hp.max())), 0.0)
    rgba[..., 3] = np.clip(alpha, 0, 0.55)
    ax.imshow(rgba, origin="lower", extent=extent, aspect="equal",
              interpolation="nearest")

    from matplotlib import patheffects as pe
    from matplotlib.lines import Line2D

    md_x, md_y = float(data["Driver"]["x"].mean()), float(data["Driver"]["y"].mean())
    mp_x, mp_y = float(data["Passenger"]["x"].mean()), float(data["Passenger"]["y"].mean())
    dash = (0, (1.4, 1.2))
    # crosshairs: full-height x line + a horizontal segment that does not
    # overlap the other role's segment (both mean-y values are nearly equal)
    for xx, yy, x0, x1, col in ((md_x, md_y, 0.0, md_x, "#1565c0"),
                                (mp_x, mp_y, mp_x, x_max, "#c62828")):
        for art in (ax.axvline(xx, color=col, linestyle=dash, linewidth=1.6),
                    ax.plot([x0, x1], [yy, yy], color=col, linestyle=dash,
                            linewidth=1.6)[0]):
            art.set_path_effects([pe.Stroke(linewidth=2.8, foreground="white",
                                            alpha=0.9), pe.Normal()])
    ax.set_xlim(0, x_max)
    ax.set_ylim(0, y_max)
    ax.set_xlabel("mean x (normalized)" if normalized else "mean x (mm)", fontsize=8)
    ax.set_ylabel("mean y (normalized)" if normalized else "mean y (mm)", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.text(0.012, 0.982,
            f"Driver mean ({md_x:.2f}, {md_y:.2f})", transform=ax.transAxes,
            color="#1565c0", fontsize=6.0, va="top", ha="left",
            bbox=dict(fc="white", ec="none", alpha=0.8, pad=0.7), zorder=10)
    ax.text(0.988, 0.982,
            f"Passenger mean ({mp_x:.2f}, {mp_y:.2f})", transform=ax.transAxes,
            color="#c62828", fontsize=6.0, va="top", ha="right",
            bbox=dict(fc="white", ec="none", alpha=0.8, pad=0.7), zorder=10)
    color_handles = [Patch(fc="#4a90d9", label="Driver windows"),
                     Patch(fc="#d9534f", label="Passenger windows"),
                     Patch(fc="#8a5aa8", label="overlap")]
    ax.legend(handles=color_handles, loc="upper center",
              bbox_to_anchor=(0.5, -0.24), ncol=3, fontsize=6.2,
              frameon=False, handlelength=1.2, columnspacing=1.0,
              borderaxespad=0.1)
    fig.subplots_adjust(left=0.15, right=0.99, top=0.98, bottom=0.30)

    suffix = f"_{data_format}" if data_format else ""
    suffix += "_norm" if normalized else ""
    out_png = f"{output_stem}{suffix}.png"
    out_pdf = f"{output_stem}{suffix}.pdf"
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_png} and {out_pdf}")


def plot_both_formats_heatmap_merged(base_dir, output_stem, point_type="mean",
                                     normalized=False):
    old_data = load_xy_positions_by_label(base_dir, point_type, "old", normalized)
    new_data = load_xy_positions_by_label(base_dir, point_type, "new", normalized)
    combined = {
        role: {"x": np.concatenate([old_data[role]["x"], new_data[role]["x"]]),
               "y": np.concatenate([old_data[role]["y"], new_data[role]["y"]])}
        for role in ("Driver", "Passenger")
    }
    _plot_heatmap_merged(combined, output_stem, point_type, "both", normalized)


def main():
    parser = argparse.ArgumentParser(
        description="Plot mean (x, y) touch positions on a square screen-sized canvas."
    )
    parser.add_argument(
        "--base_dir",
        default="data",
        help="Root folder containing per-label subfolders with *_win*.csv files",
    )
    parser.add_argument(
        "--output",
        default="touch_positions_xy",
        help="Output file stem without extension",
    )
    parser.add_argument(
        "--point-type",
        choices=["start", "mean", "end", "all"],
        default="all",
        help="Which touch position to plot (default: all)",
    )
    parser.add_argument(
        "--data-format",
        choices=["old", "new", "all", "both"],
        default="all",
        help="Filter by old-format, new-format, all, or overlay both on one plot (default: all)",
    )
    parser.add_argument(
        "--normalize",
        action="store_true",
        help="Normalize positions to [0, 1] within the selected data format for cross-resolution comparison",
    )
    parser.add_argument(
        "--heatmap-layout",
        choices=["split", "merged"],
        default="split",
        help="heatmap layout: split (two panels) or merged (one panel, blue=driver, red=passenger)",
    )
    parser.add_argument(
        "--style",
        choices=["scatter", "heatmap"],
        default="scatter",
        help="scatter (default) or 2D-density heatmap with log color scale",
    )
    args = parser.parse_args()

    fmt = None if args.data_format == "all" else args.data_format
    if args.point_type == "all":
        plot_all_xy_positions(args.base_dir, args.output, fmt, args.normalize)
    elif args.data_format == "both":
        if args.style == "heatmap":
            if args.heatmap_layout == "merged":
                plot_both_formats_heatmap_merged(args.base_dir, args.output, args.point_type, args.normalize)
            else:
                plot_both_formats_heatmap(args.base_dir, args.output, args.point_type, args.normalize)
        else:
            plot_both_formats_overlay(args.base_dir, args.output, args.point_type, args.normalize)
    else:
        data = load_xy_positions_by_label(args.base_dir, args.point_type, fmt, args.normalize)
        if args.style == "heatmap":
            _plot_heatmap(data, args.output, args.point_type, fmt, args.normalize)
        else:
            plot_xy_positions_by_label(data, args.output, args.point_type, fmt, args.normalize)


if __name__ == "__main__":
    main()
