"""Unit tests for data loading and preprocessing modules."""

import numpy as np
import pandas as pd

from src.config import FEATURE_COLUMNS, TARGET_COLUMN
from src.data_loader import inspect_dataset, load_dataset
from src.preprocessing import build_preprocessor, prepare_train_test_data


def test_load_dataset_schema_and_shape():
    df = load_dataset()
    assert df.shape == (500, 6)
    for col in FEATURE_COLUMNS + [TARGET_COLUMN]:
        assert col in df.columns
    assert set(df[TARGET_COLUMN].unique()) == {"pass", "fail"}


def test_inspect_dataset_summary():
    df = load_dataset()
    summary = inspect_dataset(df)
    assert summary["shape"] == (500, 6)
    assert summary["duplicate_rows"] == 0
    assert sum(summary["missing_values"].values()) == 0
    assert summary["class_counts"]["fail"] == 465
    assert summary["class_counts"]["pass"] == 35


def test_stratified_split_preserves_class_balance():
    df = load_dataset()
    prepared = prepare_train_test_data(df)
    X_train = prepared["X_train"]
    X_test = prepared["X_test"]
    y_train = prepared["y_train"]
    y_test = prepared["y_test"]

    assert len(X_train) == 400
    assert len(X_test) == 100
    assert y_train.value_counts()["pass"] == 28
    assert y_test.value_counts()["pass"] == 7
    assert y_train.value_counts()["fail"] == 372
    assert y_test.value_counts()["fail"] == 93


def test_preprocessor_handles_missing_and_unseen_values():
    df = load_dataset()
    prepared = prepare_train_test_data(df)
    preprocessor = prepared["preprocessor"]
    X_train_t = preprocessor.fit_transform(prepared["X_train"])

    assert not np.isnan(X_train_t).any()
    # 4 numeric features + 2 one-hot internet_access columns ('no', 'yes')
    assert X_train_t.shape == (400, 6)

    dirty_sample = pd.DataFrame(
        [
            {
                "study_hours": np.nan,
                "attendance_pct": 80.0,
                "assignment_score": 70.0,
                "internal_marks": np.nan,
                "internet_access": "unknown_value",
            }
        ]
    )
    transformed = preprocessor.transform(dirty_sample)
    assert transformed.shape == (1, 6)
    assert not np.isnan(transformed).any()
