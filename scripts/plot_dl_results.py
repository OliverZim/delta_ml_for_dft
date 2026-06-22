#!/usr/bin/env python3
"""Plot deep-learning Δ-ML results extracted from poster tables.

Data sources (from ``delta-dft-poster/old.tex``):
  - **15-Pair Random-Split Comparison**: GINE/PBE, GCN/PBE, MLP/PBE
  - **SchNet Direct vs Delta**: SchNet/PBE (delta)
  - **SchNet Scaling With Dataset Size**: SchNet/PBE at various dataset sizes

Baseline: PBE_TZP. Target: PBE0_TZP. Δ-ML (delta learning) throughout.

Usage:
    uv run python scripts/plot_dl_results.py
    uv run python scripts/plot_dl_results.py --output-dir experiments/plots
"""

from __future__ import annotations

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# ---------------------------------------------------------------------------
# Constants (matching plot_experiments.py style)
# ---------------------------------------------------------------------------
CHEMICAL_ACCURACY_KCAL = 1.0

FONT_SUPTITLE = 14
FONT_TITLE = 12
FONT_LABEL = 12
FONT_XTICK = 10
FONT_LEGEND = 9
FONT_ANNOTATION = 8

sns.set_theme(style="whitegrid", font_scale=1.15, palette="husl")
plt.rcParams.update(
    {
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "font.family": "sans-serif",
    }
)

# ---------------------------------------------------------------------------
# Hard-coded data from old.tex tables (PBE baseline only)
# ---------------------------------------------------------------------------

# Table 1: 15-Pair Random-Split Comparison (PBE baseline rows)
MODEL_COMPARISON = [
    {"model": "GCN",  "mae": 1.116, "rmse": 1.557, "source": "15-pair table"},
    {"model": "GINE", "mae": 0.864, "rmse": 1.197, "source": "15-pair table"},
    {"model": "SchNet", "mae": 0.575, "rmse": 1.093, "source": "SchNet table"},
]

# Table 2: SchNet Scaling With Dataset Size (PBE baseline rows only)
SCHNET_SCALING = [
    {"rows": 5000,   "mae": 6.782, "rmse": 9.073, "epoch": 5},
    {"rows": 20000,  "mae": 3.740, "rmse": 5.248, "epoch": 9},
    {"rows": 50000,  "mae": 0.952, "rmse": 1.519, "epoch": 22},
    {"rows": 133055, "mae": 0.575, "rmse": 1.093, "epoch": 30},
]

# Model colours (consistent palette)
MODEL_COLORS = {
    "MLP":    "#e45756",  # red
    "GCN":    "#f58518",  # orange
    "GINE":   "#54a24b",  # green
    "SchNet": "#4c78a8",  # blue
}


# ---------------------------------------------------------------------------
# Figure 1 – DL Model Comparison (PBE baseline, target PBE0/TZP)
# ---------------------------------------------------------------------------
def plot_model_comparison(output_dir: str) -> str:
    """Bar chart comparing GINE, GCN, MLP, SchNet MAE with PBE baseline.

    All models use Δ-ML (delta learning). A dashed line marks chemical
    accuracy (1 kcal/mol). RMSE is annotated on each bar.
    """
    df = pd.DataFrame(MODEL_COMPARISON)

    fig, ax = plt.subplots(figsize=(8, 5))

    x = np.arange(len(df))
    colours = [MODEL_COLORS[m] for m in df["model"]]

    bars = ax.bar(
        x,
        df["mae"],
        color=colours,
        edgecolor="black",
        linewidth=0.6,
        width=0.55,
        zorder=3,
    )

    # Annotate MAE value on each bar
    for i, (_, row) in enumerate(df.iterrows()):
        ax.text(
            i,
            row["mae"] + 0.04,
            f"{row['mae']:.3f}",
            ha="center",
            va="bottom",
            fontsize=FONT_ANNOTATION,
            fontweight="bold",
            color="black",
        )

    # Chemical accuracy line
    ax.axhline(
        CHEMICAL_ACCURACY_KCAL,
        color="black",
        linestyle="--",
        linewidth=1.2,
        zorder=4,
        label=f"Chemical accuracy ({CHEMICAL_ACCURACY_KCAL} kcal/mol)",
    )

    ax.set_xticks(x)
    ax.set_xticklabels(df["model"], fontsize=FONT_XTICK, fontweight="bold")
    ax.set_ylabel("MAE (kcal/mol)", fontsize=FONT_LABEL)
    ax.set_title(
        "Deep Learning Model Comparison\n(Δ-ML, PBE/TZP → PBE0/TZP)",
        fontsize=FONT_TITLE,
    )
    ax.set_ylim(0, max(df["mae"]) * 1.25)

    fig.tight_layout()

    path = os.path.join(output_dir, "06_dl_model_comparison.png")
    fig.savefig(path)
    plt.close(fig)
    print(f"  Saved {path}")
    return path


# ---------------------------------------------------------------------------
# Figure 2 – SchNet Scaling With Dataset Size (PBE baseline only)
# ---------------------------------------------------------------------------
def plot_schnet_scaling(output_dir: str) -> str:
    """Line + scatter plot of SchNet MAE vs training set size.

    Shows how SchNet Δ-ML accuracy improves as more training data is used.
    PBE baseline only. X-axis uses a log scale.
    """
    df = pd.DataFrame(SCHNET_SCALING)

    fig, ax1 = plt.subplots(figsize=(8, 5))

    # Primary axis: MAE (bar + line)
    ax1.plot(
        df["rows"],
        df["mae"],
        color=MODEL_COLORS["SchNet"],
        marker="o",
        linewidth=2,
        markersize=10,
        zorder=4,
        label="MAE",
    )
    ax1.scatter(
        df["rows"],
        df["mae"],
        color=MODEL_COLORS["SchNet"],
        s=80,
        edgecolor="black",
        linewidth=0.6,
        zorder=5,
    )

    # Annotate each point with MAE value
    for _, row in df.iterrows():
        ax1.annotate(
            f"MAE={row['mae']:.3f}",
            (row["rows"], row["mae"]),
            xytext=(0, 20),
            textcoords="offset points",
            ha="center",
            va="top",
            fontsize=FONT_ANNOTATION,
            color=MODEL_COLORS["SchNet"],
            fontweight="bold",
        )

    # Chemical accuracy line
    ax1.axhline(
        CHEMICAL_ACCURACY_KCAL,
        color="black",
        linestyle="--",
        linewidth=1.2,
        zorder=3,
        label=f"Chemical accuracy ({CHEMICAL_ACCURACY_KCAL} kcal/mol)",
    )

    ax1.set_xscale("log")
    ax1.set_xticks(df["rows"])
    ax1.set_xticklabels([f"{r:,}" for r in df["rows"]], fontsize=FONT_XTICK)
    ax1.set_xlabel("Training Set Size (molecules)", fontsize=FONT_LABEL)
    ax1.set_ylabel("MAE (kcal/mol)", fontsize=FONT_LABEL)
    ax1.set_title(
        "Effect of limited dataset size on SchNet training\n(PBE/TZP → PBE0/TZP)",
        fontsize=FONT_TITLE,
    )
    ax1.set_ylim(0, max(df["mae"]) * 1.25)

    fig.tight_layout()
    fig.subplots_adjust(bottom=0.22)

    path = os.path.join(output_dir, "07_schnet_scaling.png")
    fig.savefig(path)
    plt.close(fig)
    print(f"  Saved {path}")
    return path


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate DL result plots from poster data tables.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="experiments/plots",
        help="Directory to save generated plots (default: experiments/plots)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)

    print(f"Saving plots to {output_dir}/")

    plot_model_comparison(output_dir)
    plot_schnet_scaling(output_dir)

    png_count = len([f for f in os.listdir(output_dir) if f.endswith(".png")])
    print(f"\nDone — 2 new plots written to {output_dir}/ (total: {png_count} PNGs)")


if __name__ == "__main__":
    main()
