"""Exploratory Data Analysis (EDA) script for the student performance dataset."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.config import (
    CLASS_ORDER,
    DATA_PATH,
    EDA_REPORTS_DIR,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
)
from src.data_loader import inspect_dataset, load_dataset, print_dataset_summary


def generate_eda_plots(df: pd.DataFrame, output_dir: Path = EDA_REPORTS_DIR) -> list[Path]:
    """Generate and save EDA visualizations to output_dir."""
    output_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", palette="Set2")
    saved_paths: list[Path] = []

    # 1. Pass vs Fail distribution (count + percentage annotations)
    fig, ax = plt.subplots(figsize=(7, 5))
    counts = df[TARGET_COLUMN].value_counts().reindex(CLASS_ORDER, fill_value=0)
    palette = {"fail": "#d9534f", "pass": "#5cb85c"}
    bars = ax.bar(
        counts.index,
        counts.values,
        color=[palette[c] for c in counts.index],
        edgecolor="black",
        alpha=0.9,
    )
    total = len(df)
    for bar, count in zip(bars, counts.values):
        pct = (count / total) * 100 if total else 0
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(counts.values) * 0.02,
            f"{count} ({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
        )
    ax.set_title("Student Performance Class Distribution (Imbalanced Target)", fontsize=13)
    ax.set_xlabel("Result")
    ax.set_ylabel("Number of Students")
    ax.set_ylim(0, max(counts.values) * 1.15)
    fig.tight_layout()
    dist_path = output_dir / "class_distribution.png"
    fig.savefig(dist_path, dpi=150)
    plt.close(fig)
    saved_paths.append(dist_path)

    # 2. Numeric features vs Academic Performance (boxplots grid)
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    for ax, feature in zip(axes.flat, NUMERIC_FEATURES):
        sns.boxplot(
            data=df,
            x=TARGET_COLUMN,
            y=feature,
            hue=TARGET_COLUMN,
            order=CLASS_ORDER,
            palette=palette,
            legend=False,
            ax=ax,
        )
        ax.set_title(f"{feature} by Result", fontsize=11)
        ax.set_xlabel("Result")
        ax.set_ylabel(feature)
    fig.suptitle("Numeric Academic Features vs Student Result", fontsize=14, y=1.01)
    fig.tight_layout()
    box_path = output_dir / "features_vs_result_boxplots.png"
    fig.savefig(box_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(box_path)

    # 3. Attendance % vs Internal Marks scatter colored by Result
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.scatterplot(
        data=df,
        x="attendance_pct",
        y="internal_marks",
        hue=TARGET_COLUMN,
        style="internet_access",
        palette=palette,
        alpha=0.8,
        s=65,
        ax=ax,
    )
    ax.set_title("Attendance % vs Internal Marks by Result & Internet Access", fontsize=13)
    ax.set_xlabel("Attendance Percentage (%)")
    ax.set_ylabel("Internal Marks")
    fig.tight_layout()
    scatter_path = output_dir / "attendance_vs_internal_marks.png"
    fig.savefig(scatter_path, dpi=150)
    plt.close(fig)
    saved_paths.append(scatter_path)

    # 4. Study Hours & Assignment Score relationship + Internet Access pass rate
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.scatterplot(
        data=df,
        x="study_hours",
        y="assignment_score",
        hue=TARGET_COLUMN,
        palette=palette,
        alpha=0.8,
        ax=axes[0],
    )
    axes[0].set_title("Study Hours vs Assignment Score by Result", fontsize=12)

    ctab = pd.crosstab(df["internet_access"], df[TARGET_COLUMN], normalize="index") * 100
    ctab = ctab.reindex(columns=CLASS_ORDER, fill_value=0)
    ctab.plot(
        kind="bar",
        stacked=True,
        color=[palette[c] for c in CLASS_ORDER],
        ax=axes[1],
        edgecolor="black",
    )
    axes[1].set_title("Pass/Fail Rate (%) by Internet Access", fontsize=12)
    axes[1].set_xlabel("Internet Access")
    axes[1].set_ylabel("Percentage (%)")
    axes[1].tick_params(axis="x", rotation=0)
    fig.tight_layout()
    rel_path = output_dir / "feature_relationships.png"
    fig.savefig(rel_path, dpi=150)
    plt.close(fig)
    saved_paths.append(rel_path)

    return saved_paths


def save_eda_summary(df: pd.DataFrame, output_dir: Path = EDA_REPORTS_DIR) -> Path:
    """Save JSON summary of dataset inspection and grouped feature means."""
    output_dir.mkdir(parents=True, exist_ok=True)
    info = inspect_dataset(df)
    grouped_means = (
        df.groupby(TARGET_COLUMN)[NUMERIC_FEATURES].mean().round(3).to_dict(orient="index")
    )
    payload = {
        "shape": list(info["shape"]),
        "columns": info["columns"],
        "dtypes": info["dtypes"],
        "missing_values": info["missing_values"],
        "duplicate_rows": info["duplicate_rows"],
        "class_counts": info["class_counts"],
        "class_proportions": info["class_proportions"],
        "grouped_numeric_means": grouped_means,
    }
    summary_path = output_dir / "eda_summary.json"
    summary_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return summary_path


def run_eda(filepath: Path | str = DATA_PATH, output_dir: Path = EDA_REPORTS_DIR) -> None:
    """Execute full EDA inspection, print summary, and save plots + JSON report."""
    df = load_dataset(filepath)
    info = inspect_dataset(df)
    print_dataset_summary(info)
    saved_plots = generate_eda_plots(df, output_dir)
    summary_path = save_eda_summary(df, output_dir)
    print("\nSaved EDA artifacts:")
    for path in saved_plots + [summary_path]:
        print(f"  - {path}")


if __name__ == "__main__":
    run_eda()
