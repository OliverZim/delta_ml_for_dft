#!/usr/bin/env python3
"""Parse DFT delta-learning experiment results and generate publication-quality figures.

Usage:
    uv run python scripts/plot_experiments.py
    uv run python scripts/plot_experiments.py \\
        --experiments-dir experiments --output-dir scripts/plots

The script auto-discovers all ``step*/`` subdirectories in the experiments folder,
parses their ``results.json`` and ``config.json`` files, and produces five figures
saved as PNG (300 DPI).

Figures
-------
1. **overview**       — Bar chart of outer mean MAE (kcal/mol) split by functional
                       family, with chemical-accuracy threshold (1 kcal/mol).
2. **baseline_impact** — How different baselines affect delta-ML accuracy for each
                       target family, including same-functional TZP reference.
3. **approach**        — Delta-ML vs Baseline-as-Input vs Direct prediction
                       (Steps 1, 3, 4) for both functional families.
4. **basis_gap**       — Effect of baseline basis set quality on delta-ML MAE
                       (Step 5, same-functional baselines only).
5. **generalization**  — Holdout MAE vs CV MAE scatter across all experiments.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
EV_TO_KCAL = 23.0605
CHEMICAL_ACCURACY_KCAL = 1.0  # ~0.04336 eV


def _kcal(ev: float | None) -> float | None:
    """Convert eV to kcal/mol. Passes None through."""
    if ev is None:
        return None
    return ev * EV_TO_KCAL


# Uniform font sizes across all plots
FONT_SUPTITLE = 14    # Shared figure titles
FONT_TITLE = 11       # Subplot and individual plot titles
FONT_LABEL = 12       # Axis labels (y-label, x-label, shared fig.text)
FONT_XTICK = 8        # X-tick labels
FONT_LEGEND = 8.5     # Legend text
FONT_ANNOTATION = 7   # Holdout numbers on bars

# Plotting style
sns.set_theme(style="whitegrid", font_scale=1.15, palette="husl")
plt.rcParams.update(
    {
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "font.family": "sans-serif",
    }
)

# Distinct colour per step category
STEP_PALETTE = {
    "step1": "#4c78a8",  # blue
    "step2": "#f58518",  # orange
    "step3": "#54a24b",  # green
    "step4": "#e45756",  # red
    "step5": "#72b7b2",  # teal
}

# Single source of truth for x-tick labels — all plots use this.
XTICK_LABELS: dict[str, str] = {
    "step1a_pbe_model_selection": "PBE/TZP → PBE0/TZP",
    "step1b_blyp_model_selection": "BLYP/TZP → B3LYP/TZP",
    "step2a_pbe-d_to_pbe0": "PBE-D/TZP → PBE0/TZP",
    "step2b_blyp-d_to_b3lyp": "BLYP-D/TZP → B3LYP/TZP",
    "step2c_lda_to_pbe0": "LDA/TZP → PBE0/TZP",
    "step2d_lda_to_b3lyp": "LDA/TZP → B3LYP/TZP",
    "step2e_gfnxtb_to_pbe0": "GFN-xTB → PBE0/TZP",
    "step2f_gfnxtb_to_b3lyp": "GFN-xTB → B3LYP/TZP",
    "step2g_pbe_dzp_to_pbe0": "PBE/DZP → PBE0/TZP",
    "step2h_blyp_dzp_to_b3lyp": "BLYP/DZP → B3LYP/TZP",
    "step3a_pbe_baseline_input": "PBE/TZP → PBE0/TZP (BL as input)",
    "step3b_blyp_baseline_input": "BLYP/TZP → B3LYP/TZP (BL as input)",
    "step4a_pbe_direct": "PBE0/TZP (direct)",
    "step4b_blyp_direct": "B3LYP/TZP (direct)",
    "step5a_pbe_sz_to_pbe0_tzp": "PBE/SZ → PBE0/TZP",
    "step5b_pbe0_sz_to_pbe0_tzp": "PBE0/SZ → PBE0/TZP",
    "step5c_pbe0_dzp_to_pbe0_tzp": "PBE0/DZP → PBE0/TZP",
    "step5d_blyp_sz_to_b3lyp_tzp": "BLYP/SZ → B3LYP/TZP",
    "step5e_b3lyp_sz_to_b3lyp_tzp": "B3LYP/SZ → B3LYP/TZP",
    "step5f_b3lyp_dzp_to_b3lyp_tzp": "B3LYP/DZP → B3LYP/TZP",
}


def _step_category(step_dir: str) -> str:
    """Extract 'step1'–'step5' from a dir name like 'step1a_pbe_model_selection'."""
    base = step_dir.split("_")[0]  # "step1a"
    return base[:5]  # "step1" (strip trailing letter)


def _parse_experiment(step_dir: str, results_path: str) -> dict | None:
    """Load a single experiment run and return a flat result dictionary.

    Returns None if the result file cannot be parsed.
    """
    exp_dir = os.path.dirname(results_path)
    config_path = os.path.join(exp_dir, "config.json")

    with open(results_path) as f:
        results = json.load(f)

    config = {}
    if os.path.exists(config_path):
        with open(config_path) as f:
            config = json.load(f)

    # --- metadata from config ---
    data_cfg = config.get("data", {})
    target = data_cfg.get("target", "?")
    baseline = data_cfg.get("baseline")
    use_delta_ml = config.get("use_delta_ml", False)
    use_baseline_as_input = config.get("use_baseline_as_input", False)
    n_train_candidates = len(config.get("train_candidates", []))

    # --- outer fold performance ---
    fold_rows = results.get("outer_fold_table", [])
    outer_maes = [r["outer_mae"] for r in fold_rows if "outer_mae" in r]
    outer_mean = float(np.mean(outer_maes)) if outer_maes else None
    outer_std = float(np.std(outer_maes, ddof=1)) if len(outer_maes) > 1 else 0.0

    # --- holdout metrics ---
    hm = results.get("holdout_metrics", {})
    # delta-ML experiments store both delta_* and target_* (identical for target error)
    # direct-prediction experiments store un-prefixed names
    holdout_target_mae = hm.get("target_mae", hm.get("mae"))
    holdout_rmse = hm.get("target_rmse", hm.get("rmse"))
    holdout_r2 = hm.get("target_r2", hm.get("r2"))
    holdout_pearson_r = hm.get("target_pearson_r", hm.get("pearson_r"))

    # --- best candidate ---
    final = results.get("final_selection", {})
    best_cfg = final.get("best_candidate_config", {})
    featurizer = best_cfg.get("molecule_featurizer", {}).get("name", "?")
    model = best_cfg.get("model", {}).get("name", "?")
    best_candidate_label = f"{featurizer} + {model}"

    return {
        "step_dir": step_dir,
        "step_category": _step_category(step_dir),
        "target": target,
        "baseline": baseline if baseline else "None",
        "use_delta_ml": use_delta_ml,
        "use_baseline_as_input": use_baseline_as_input,
        "n_candidates": n_train_candidates,
        "outer_mean_mae": outer_mean,
        "outer_std_mae": outer_std,
        "outer_maes": outer_maes,
        "holdout_target_mae": holdout_target_mae,
        "holdout_rmse": holdout_rmse,
        "holdout_r2": holdout_r2,
        "holdout_pearson_r": holdout_pearson_r,
        "best_candidate_label": best_candidate_label,
        # Single label for x-ticks
        "xtick_label": XTICK_LABELS.get(step_dir, step_dir),
    }


def discover_experiments(experiments_dir: str) -> pd.DataFrame:
    """Find all experiment results, keeping only the latest run per step_dir."""
    pattern = os.path.join(experiments_dir, "step*/**/results.json")
    all_files = sorted(glob.glob(pattern, recursive=True))

    if not all_files:
        print(
            f"  ERROR: No results.json found under "
            f"{experiments_dir / 'step*' / '**' / 'results.json'}"
        )
        sys.exit(1)

    # Group by step_dir, keep the most recent (last alphabetically = latest timestamp)
    runs_by_step: dict[str, str] = {}
    for rf in all_files:
        rel_path = os.path.relpath(rf, experiments_dir)
        step_dir = rel_path.split(os.sep)[0]
        # Later timestamp → larger string → max keeps the latest
        runs_by_step[step_dir] = max(rf, runs_by_step.get(step_dir, rf))

    records = []
    for step_dir, rf in sorted(runs_by_step.items()):
        rec = _parse_experiment(step_dir, rf)
        if rec is not None:
            records.append(rec)

    df = pd.DataFrame(records)
    # Sort by step category then step_dir for stable ordering
    df["sort_key"] = df["step_dir"].map(
        {s: i for i, s in enumerate(sorted(df["step_dir"].unique()))}
    )
    df = df.sort_values("sort_key").reset_index(drop=True)
    return df


# ---------------------------------------------------------------------------
# Figure 1 – Overview: split into PBE / BLYP subplots
# ---------------------------------------------------------------------------
def plot_overview(df: pd.DataFrame, output_dir: str) -> str:
    """Bar chart of outer mean MAE (kcal/mol) split by functional family.

    Two subplots (PBE-family, BLYP-family) with a shared y-axis.  A dashed
    horizontal line marks chemical accuracy (1 kcal/mol).
    """
    from matplotlib.patches import Patch

    pbe_exps = [
        "step4a_pbe_direct",
        "step1a_pbe_model_selection",
        "step3a_pbe_baseline_input",
        "step2e_gfnxtb_to_pbe0",
        "step2c_lda_to_pbe0",
        "step2a_pbe-d_to_pbe0",
        "step5a_pbe_sz_to_pbe0_tzp",
        "step5b_pbe0_sz_to_pbe0_tzp",
        "step5c_pbe0_dzp_to_pbe0_tzp",
    ]
    blyp_exps = [
        "step4b_blyp_direct",
        "step1b_blyp_model_selection",
        "step3b_blyp_baseline_input",
        "step2f_gfnxtb_to_b3lyp",
        "step2d_lda_to_b3lyp",
        "step2b_blyp-d_to_b3lyp",
        "step5d_blyp_sz_to_b3lyp_tzp",
        "step5e_b3lyp_sz_to_b3lyp_tzp",
        "step5f_b3lyp_dzp_to_b3lyp_tzp",
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6), sharey=True)

    for ax, exp_list, title, colour_map in [
        (ax1, pbe_exps, "PBE-family experiments (target: PBE0/TZP)", "PBE"),
        (ax2, blyp_exps, "BLYP-family experiments (target: B3LYP/TZP)", "BLYP"),
    ]:
        existing = set(df["step_dir"])
        available = [s for s in exp_list if s in existing]
        subset = df[df["step_dir"].isin(available)].copy()
        # Keep order as listed in exp_list
        subset["order"] = subset["step_dir"].map({s: i for i, s in enumerate(exp_list)})
        subset = subset.sort_values("order")

        x = np.arange(len(subset))
        colours = [STEP_PALETTE[cat] for cat in subset["step_category"]]

        means_kcal = [_kcal(v) for v in subset["outer_mean_mae"]]
        stds_kcal = [_kcal(v) for v in subset["outer_std_mae"]]

        ax.bar(
            x,
            means_kcal,
            yerr=stds_kcal,
            color=colours,
            edgecolor="black",
            linewidth=0.5,
            capsize=3,
            width=0.6,
        )

        # Chemical-accuracy line
        ax.axhline(
            CHEMICAL_ACCURACY_KCAL,
            color="black",
            linestyle="--",
            linewidth=1.2,
        )

        # Annotate bars with holdout MAE (kcal/mol)
        for i, (_, row) in enumerate(subset.iterrows()):
            hold = _kcal(row.get("holdout_target_mae"))
            if hold is not None:
                y = means_kcal[i] + (stds_kcal[i] or 0) + 0.04
                ax.text(
                    i,
                    y,
                    f"H={hold:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=FONT_ANNOTATION,
                    rotation=0,
                    color="gray",
                )

        # Axis labels
        labels = subset["xtick_label"].tolist()
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=FONT_XTICK)
        ax.set_title(title, fontsize=FONT_TITLE)

    # Shared y-axis label
    fig.text(
        0.04,
        0.5,
        "CV MAE (kcal/mol)",
        va="center",
        rotation="vertical",
        fontsize=FONT_LABEL,
    )

    # Single legend at the bottom
    legend_handles = [
        Patch(
            color=STEP_PALETTE["step1"], label="Step 1: Model selection (9 candidates)"
        ),
        Patch(color=STEP_PALETTE["step2"], label="Step 2: Baseline accuracy sweep"),
        Patch(color=STEP_PALETTE["step3"], label="Step 3: Baseline as input feature"),
        Patch(color=STEP_PALETTE["step4"], label="Step 4: Direct prediction"),
        Patch(color=STEP_PALETTE["step5"], label="Step 5: Basis set gap"),
        plt.Line2D(
            [0],
            [0],
            color="black",
            linestyle="--",
            label=f"Chemical accuracy ({CHEMICAL_ACCURACY_KCAL} kcal/mol)",
        ),
        Patch(
            color="gray",
            alpha=0.3,
            label="H=... Holdout MAE (kcal/mol)",
        ),
    ]
    # fig.legend(
    #     handles=legend_handles,
    #     loc="lower center",
    #     ncol=7,
    #     fontsize=FONT_LEGEND,
    #     framealpha=0.9,
    #     bbox_to_anchor=(0.5, -0.08),
    # )

    fig.suptitle(
        "Overview for all experiments based on classical ML", fontsize=FONT_SUPTITLE, y=0.98
    )
    fig.tight_layout(rect=[0.05, 0.08, 1, 0.92])
    fig.subplots_adjust(wspace=0.08)

    path = os.path.join(output_dir, "01_overview.png")
    fig.savefig(path)
    plt.close(fig)
    print(f"  Saved {path}")
    return path


# ---------------------------------------------------------------------------
# Figure 2 – Baseline accuracy impact (Step 2 + step1 TZP reference)
# ---------------------------------------------------------------------------
def plot_baseline_impact(df: pd.DataFrame, output_dir: str) -> str:
    """Bar chart comparing Δ-ML accuracy across baselines.

    For each target family (PBE0/TZP, B3LYP/TZP) bars show:
      - Step 2 baselines (PBE-D/DZP, LDA/TZP, GFN-xTB)
      - Plus the same-functional TZP baseline from Step 1 as a reference point.
    """
    # Baseline-sweep experiments per family, plus the step1 TZP reference
    pbe_baselines = [
        "step2e_gfnxtb_to_pbe0",
        "step2c_lda_to_pbe0",
        "step2g_pbe_dzp_to_pbe0",
        "step1a_pbe_model_selection",
        "step2a_pbe-d_to_pbe0",
    ]
    blyp_baselines = [
        "step2f_gfnxtb_to_b3lyp",
        "step2d_lda_to_b3lyp",
        "step2h_blyp_dzp_to_b3lyp",
        "step1b_blyp_model_selection",
        "step2b_blyp-d_to_b3lyp",
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5), sharey=True)

    for ax, exp_list, title in [
        (ax1, pbe_baselines, "PBE-family\nTarget: PBE0/TZP"),
        (ax2, blyp_baselines, "BLYP-family\nTarget: B3LYP/TZP"),
    ]:
        records = []
        for step_key in exp_list:
            row = df[df["step_dir"] == step_key]
            if row.empty:
                continue
            r = row.iloc[0]
            records.append(
                {
                    "label": XTICK_LABELS.get(step_key, step_key),
                    "mean": _kcal(r["outer_mean_mae"]),
                    "std": _kcal(r["outer_std_mae"]),
                    "holdout": _kcal(r["holdout_target_mae"]),
                    "is_step1": step_key.startswith("step1"),
                }
            )

        if not records:
            continue

        df_rec = pd.DataFrame(records)
        x = np.arange(len(df_rec))

        # Colour: step1 reference in blue, others in orange; GFN-xTB in red
        colours = []
        for _, r in df_rec.iterrows():
            if r["is_step1"]:
                colours.append(STEP_PALETTE["step1"])
            elif "GFN" in r["label"]:
                colours.append(STEP_PALETTE["step4"])
            else:
                colours.append("#f58518")  # step2 orange

        ax.bar(
            x,
            df_rec["mean"],
            yerr=df_rec["std"],
            color=colours,
            edgecolor="black",
            linewidth=0.5,
            capsize=4,
            width=0.5,
        )

        # Annotate holdout
        for i, (_, r) in enumerate(df_rec.iterrows()):
            if r["holdout"] is not None:
                ax.text(
                    i,
                    r["mean"] + (r["std"] or 0) + 0.04,
                    f"H={r['holdout']:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=FONT_ANNOTATION,
                    color="gray",
                )

        ax.axhline(CHEMICAL_ACCURACY_KCAL, color="black", linestyle="--", linewidth=1)
        ax.set_xticks(x)
        ax.set_xticklabels(df_rec["label"], rotation=45, ha="right", fontsize=FONT_XTICK)
        ax.set_title(title, fontsize=FONT_TITLE)

    ax1.set_ylabel("CV MAE (kcal/mol)", fontsize=FONT_LABEL)
    fig.suptitle("Impact of Baseline Quality on Δ-ML Accuracy", fontsize=FONT_SUPTITLE, y=1.02)
    fig.tight_layout()

    path = os.path.join(output_dir, "02_baseline_impact.png")
    fig.savefig(path)
    plt.close(fig)
    print(f"  Saved {path}")
    return path


# ---------------------------------------------------------------------------
# Figure 3 – Modeling approach: Δ-ML vs Baseline-input vs Direct (Steps 1/3/4)
# ---------------------------------------------------------------------------
def plot_approach_comparison(df: pd.DataFrame, output_dir: str) -> str:
    """Grouped bar chart comparing three modelling approaches.

    For each functional family (PBE, BLYP):
      - Δ-ML (step1)
      - Δ-ML + baseline as input (step3)
      - Direct prediction (step4)
    """
    # Map: family -> (delta_step, baseline_input_step, direct_step)
    families = {
        "PBE0_TZP": {
            "delta": "step1a_pbe_model_selection",
            "baseline_input": "step3a_pbe_baseline_input",
            "direct": "step4a_pbe_direct",
            "label": "PBE0/TZP target",
        },
        "B3LYP(VWN5)_TZP": {
            "delta": "step1b_blyp_model_selection",
            "baseline_input": "step3b_blyp_baseline_input",
            "direct": "step4b_blyp_direct",
            "label": "B3LYP/TZP target",
        },
    }

    fig, axes = plt.subplots(1, 2, figsize=(10, 5), sharey=True)
    approach_colors = {
        "Δ-ML": STEP_PALETTE["step1"],
        "Δ-ML + baseline input": STEP_PALETTE["step3"],
        "Direct prediction": STEP_PALETTE["step4"],
    }

    for ax, (target, fam) in zip(axes, families.items()):
        records = []
        for label, step_key in [
            ("Direct prediction", "direct"),
            ("Δ-ML", "delta"),
            ("Δ-ML + baseline input", "baseline_input"),
        ]:
            row = df[df["step_dir"] == fam[step_key]]
            if row.empty:
                continue
            r = row.iloc[0]
            records.append(
                {
                    "approach": label,
                    "outer_mae": _kcal(r["outer_mean_mae"]),
                    "outer_std": _kcal(r["outer_std_mae"]),
                    "holdout_mae": _kcal(r["holdout_target_mae"]),
                }
            )

        if not records:
            ax.text(
                0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes
            )
            continue

        df_rec = pd.DataFrame(records)
        x = np.arange(len(df_rec))
        colours = [approach_colors[a] for a in df_rec["approach"]]

        ax.bar(
            x,
            df_rec["outer_mae"],
            yerr=df_rec["outer_std"],
            color=colours,
            edgecolor="black",
            linewidth=0.5,
            capsize=4,
            width=0.5,
        )

        for i, (_, row) in enumerate(df_rec.iterrows()):
            h = row["holdout_mae"]
            if h is not None:
                ax.text(
                    i,
                    row["outer_mae"]
                    + row["outer_std"]
                    + max(0.1, row["outer_mae"] * 0.05),
                    f"H={h:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=FONT_ANNOTATION,
                    color="gray",
                )

        ax.axhline(
            CHEMICAL_ACCURACY_KCAL,
            color="black",
            linestyle="--",
            linewidth=1,
            label="1 kcal/mol",
        )
        ax.set_xticks(x)
        ax.set_xticklabels(df_rec["approach"], ha="center", fontsize=FONT_XTICK)
        ax.set_title(fam["label"], fontsize=FONT_TITLE)

    axes[0].set_ylabel("CV MAE (kcal/mol)", fontsize=FONT_LABEL)
    fig.suptitle(
        "Comparison for differnt modeling approaches",
        fontsize=FONT_SUPTITLE,
        y=1.02,
    )
    fig.tight_layout()

    path = os.path.join(output_dir, "03_approach_comparison.png")
    fig.savefig(path)
    plt.close(fig)
    print(f"  Saved {path}")
    return path


# ---------------------------------------------------------------------------
# Figure 4 – Basis set gap effect (Step 5, same-functional baselines only)
# ---------------------------------------------------------------------------
def plot_basis_gap(df: pd.DataFrame, output_dir: str) -> str:
    """Bar chart comparing Δ-ML accuracy across baseline basis set levels.

    Shows PBE-family and BLYP-family baselines from SZ → DZP → TZP.
    Cross-functional baselines (PBE → PBE0, BLYP → B3LYP) fill the series.
    """
    pbe_bases = [
        "step5a_pbe_sz_to_pbe0_tzp",
        "step5b_pbe0_sz_to_pbe0_tzp",
        "step5c_pbe0_dzp_to_pbe0_tzp",
        "step1a_pbe_model_selection",
    ]
    blyp_bases = [
        "step5d_blyp_sz_to_b3lyp_tzp",
        "step5e_b3lyp_sz_to_b3lyp_tzp",
        "step5f_b3lyp_dzp_to_b3lyp_tzp",
        "step1b_blyp_model_selection",
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 5), sharey=True)

    for ax, order, title in [
        (ax1, pbe_bases, "PBE0/TZP target\n(PBE-family baselines)"),
        (ax2, blyp_bases, "B3LYP/TZP target\n(BLYP-family baselines)"),
    ]:
        labels = []
        means = []
        stds = []
        holdouts = []
        colours = []

        for step_key in order:
            row = df[df["step_dir"] == step_key]
            if row.empty:
                continue
            r = row.iloc[0]
            labels.append(XTICK_LABELS.get(step_key, step_key))
            means.append(_kcal(r["outer_mean_mae"]))
            stds.append(_kcal(r["outer_std_mae"]))
            holdouts.append(_kcal(r["holdout_target_mae"]))
            colours.append(STEP_PALETTE[_step_category(step_key)])

        x = np.arange(len(labels))
        ax.bar(
            x,
            means,
            yerr=stds,
            color=colours,
            edgecolor="black",
            linewidth=0.5,
            capsize=4,
            width=0.4,
        )

        for i in range(len(labels)):
            if holdouts[i] is not None:
                ax.text(
                    i,
                    means[i] + (stds[i] or 0) + 0.02,
                    f"H={holdouts[i]:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=FONT_ANNOTATION,
                    color="gray",
                )

        ax.axhline(CHEMICAL_ACCURACY_KCAL, color="black", linestyle="--", linewidth=1)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=FONT_XTICK)
        ax.set_title(title, fontsize=FONT_TITLE)

    ax1.set_ylabel("CV MAE (kcal/mol)", fontsize=FONT_LABEL)
    fig.suptitle(
        "Effect of Baseline Quality on Δ-ML Accuracy", fontsize=FONT_SUPTITLE, y=1.02
    )
    fig.tight_layout()

    path = os.path.join(output_dir, "04_basis_gap.png")
    fig.savefig(path)
    plt.close(fig)
    print(f"  Saved {path}")
    return path


# ---------------------------------------------------------------------------
# Figure 5 – Holdout vs CV generalization gap
# ---------------------------------------------------------------------------
def plot_generalization(df: pd.DataFrame, output_dir: str) -> str:
    """Scatter plot of holdout MAE vs CV MAE (both in kcal/mol).

    Points are coloured by step category.  A dashed diagonal y=x line
    shows perfect generalization.
    """
    df_plot = df.dropna(subset=["holdout_target_mae", "outer_mean_mae"]).copy()
    if df_plot.empty:
        print("  Skipping generalization (no holdout data)")
        return ""

    fig, ax = plt.subplots(figsize=(7, 7))

    legend_labels = {
        "step1": "Step 1: Model selection (9 candidates)",
        "step2": "Step 2: Baseline accuracy sweep",
        "step3": "Step 3: Baseline as input feature",
        "step4": "Step 4: Direct prediction",
        "step5": "Step 5: Basis set gap",
    }

    for cat in ["step1", "step2", "step3", "step4", "step5"]:
        subset = df_plot[df_plot["step_category"] == cat]
        if subset.empty:
            continue
        ax.scatter(
            [_kcal(v) for v in subset["outer_mean_mae"]],
            [_kcal(v) for v in subset["holdout_target_mae"]],
            color=STEP_PALETTE[cat],
            label=legend_labels[cat],
            s=80,
            edgecolor="black",
            linewidth=0.5,
            zorder=5,
        )

    # y = x line
    lims = [
        min(ax.get_xlim()[0], ax.get_ylim()[0]),
        max(ax.get_xlim()[1], ax.get_ylim()[1]),
    ]
    ax.plot(lims, lims, "k--", linewidth=1, alpha=0.5, label="y = x")
    ax.set_xlim(lims)
    ax.set_ylim(lims)

    ax.set_xlabel("CV MAE (kcal/mol)", fontsize=FONT_LABEL)
    ax.set_ylabel("Holdout MAE (kcal/mol)", fontsize=FONT_LABEL)
    ax.set_title(
        "Performance across outliers: Holdout vs Cross-Validation Performance",
        fontsize=FONT_TITLE,
    )
    ax.legend(fontsize=FONT_LEGEND, framealpha=0.9)
    ax.set_aspect("equal")

    path = os.path.join(output_dir, "05_generalization_gap.png")
    fig.savefig(path)
    plt.close(fig)
    print(f"  Saved {path}")
    return path


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate publication-quality plots from DFT delta-learning experiments."
        ),
    )
    parser.add_argument(
        "--experiments-dir",
        type=str,
        default="experiments",
        help="Directory containing experiment output subfolders (default: experiments)",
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

    experiments_dir = args.experiments_dir
    output_dir = args.output_dir

    print(f"Discovering experiments in {experiments_dir}/ ...")
    df = discover_experiments(experiments_dir)
    print(f"  Found {len(df)} experiment runs")

    # Summary table
    print("\nExperiment summary:")
    header = (
        f"  {'Step':<35s} {'Target':<20s} {'Baseline':<20s} "
        f"{'CV MAE':>8s} {'Hold MAE':>8s}"
    )
    print(header)
    print(f"  {'-' * 35} {'-' * 20} {'-' * 20} {'-' * 8} {'-' * 8}")
    for _, row in df.iterrows():
        cv = (
            f"{row['outer_mean_mae']:.4f}" if row["outer_mean_mae"] is not None else "?"
        )
        hv = (
            f"{row['holdout_target_mae']:.4f}"
            if row["holdout_target_mae"] is not None
            else "?"
        )
        line = (
            f"  {row['step_dir']:<35s} {row['target']:<20s} "
            f"{row['baseline']:<20s} {cv:>8s} {hv:>8s}"
        )
        print(line)

    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    print(f"\nSaving plots to {output_dir}/")

    # Generate all figures
    plot_overview(df, output_dir)
    plot_baseline_impact(df, output_dir)
    plot_approach_comparison(df, output_dir)
    plot_basis_gap(df, output_dir)
    plot_generalization(df, output_dir)

    png_count = len([f for f in os.listdir(output_dir) if f.endswith(".png")])
    print(f"\nDone — {png_count} plots written to {output_dir}/")

    # Also save the parsed DataFrame for reference
    csv_path = os.path.join(output_dir, "experiment_summary.csv")
    summary_cols = [
        "step_dir",
        "step_category",
        "target",
        "baseline",
        "use_delta_ml",
        "use_baseline_as_input",
        "outer_mean_mae",
        "outer_std_mae",
        "holdout_target_mae",
        "holdout_rmse",
        "holdout_r2",
        "best_candidate_label",
    ]
    df[summary_cols].to_csv(csv_path, index=False)
    print(f"  Saved {csv_path}")


if __name__ == "__main__":
    main()
