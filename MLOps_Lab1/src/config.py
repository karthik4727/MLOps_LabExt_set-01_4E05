"""Shared configuration constants and paths for the Student Performance MLOps pipeline."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "set1_student_performance.csv"

MODELS_DIR = PROJECT_ROOT / "models"
BEST_MODEL_PATH = MODELS_DIR / "best_model.joblib"

REPORTS_DIR = PROJECT_ROOT / "reports"
EDA_REPORTS_DIR = REPORTS_DIR / "eda"
EVAL_REPORTS_DIR = REPORTS_DIR / "evaluation"

MLRUNS_DIR = PROJECT_ROOT / "mlruns"
MLFLOW_TRACKING_URI = f"sqlite:///{(PROJECT_ROOT / 'mlflow.db').as_posix()}"
MLFLOW_ARTIFACT_URI = MLRUNS_DIR.as_uri()
EXPERIMENT_NAME = "set1_student_performance_classification"

TARGET_COLUMN = "result"
POSITIVE_CLASS = "fail"  # Risk class: identifying students at risk of failing
NEGATIVE_CLASS = "pass"
CLASS_ORDER = ["fail", "pass"]

NUMERIC_FEATURES = [
    "study_hours",
    "attendance_pct",
    "assignment_score",
    "internal_marks",
]
CATEGORICAL_FEATURES = ["internet_access"]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES

RANDOM_STATE = 42
TEST_SIZE = 0.2
