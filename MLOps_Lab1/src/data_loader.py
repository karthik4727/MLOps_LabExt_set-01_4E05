"""Data loading and dataset inspection utilities."""

from pathlib import Path
from typing import Any

import pandas as pd

from src.config import DATA_PATH, FEATURE_COLUMNS, TARGET_COLUMN


def load_dataset(filepath: Path | str = DATA_PATH) -> pd.DataFrame:
    """Load the student performance CSV dataset and validate required columns."""
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at: {path}")

    df = pd.read_csv(path)
    expected_cols = set(FEATURE_COLUMNS + [TARGET_COLUMN])
    missing_cols = expected_cols - set(df.columns)
    if missing_cols:
        raise ValueError(f"Dataset is missing expected columns: {sorted(missing_cols)}")
    return df


def inspect_dataset(df: pd.DataFrame) -> dict[str, Any]:
    """Compute shape, schema, missing values, duplicates, descriptive stats, and class counts."""
    class_counts = df[TARGET_COLUMN].value_counts().to_dict()
    class_proportions = (
        df[TARGET_COLUMN].value_counts(normalize=True).round(4).to_dict()
    )
    return {
        "shape": df.shape,
        "columns": df.columns.tolist(),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "head": df.head(5),
        "missing_values": df.isnull().sum().to_dict(),
        "duplicate_rows": int(df.duplicated().sum()),
        "descriptive_stats": df.describe(include="all"),
        "class_counts": class_counts,
        "class_proportions": class_proportions,
    }


def print_dataset_summary(summary: dict[str, Any]) -> None:
    """Print formatted dataset inspection details to stdout."""
    print("=" * 60)
    print("DATASET INSPECTION SUMMARY")
    print("=" * 60)
    print(f"Shape: {summary['shape'][0]} rows x {summary['shape'][1]} columns")
    print(f"Columns: {summary['columns']}")
    print("\nFirst 5 rows:")
    print(summary["head"].to_string(index=False))
    print("\nData types:")
    for col, dtype in summary["dtypes"].items():
        print(f"  - {col}: {dtype}")
    print("\nMissing values per column:")
    for col, count in summary["missing_values"].items():
        print(f"  - {col}: {count}")
    print(f"\nDuplicate records: {summary['duplicate_rows']}")
    print("\nTarget class distribution:")
    for cls, count in summary["class_counts"].items():
        pct = summary["class_proportions"][cls] * 100
        print(f"  - {cls}: {count} ({pct:.2f}%)")
    print("\nDescriptive statistics:")
    print(summary["descriptive_stats"].to_string())
    print("=" * 60)


if __name__ == "__main__":
    dataframe = load_dataset()
    info = inspect_dataset(dataframe)
    print_dataset_summary(info)
