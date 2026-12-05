"""Unit and integration tests for training, evaluation, MLflow logging, and FastAPI inference."""

from pathlib import Path

from fastapi.testclient import TestClient

from api.main import app
from src.config import POSITIVE_CLASS
from src.data_loader import load_dataset
from src.evaluate import select_best_model
from src.preprocessing import prepare_train_test_data
from src.train import get_candidate_models, save_best_model, train_and_track_models


def test_candidate_models_handle_class_imbalance():
    candidates = get_candidate_models()
    assert "Logistic Regression" in candidates
    assert "Random Forest" in candidates
    for spec in candidates.values():
        assert spec["estimator"].class_weight == "balanced"


def test_training_evaluation_and_mlflow_tracking(tmp_path: Path):
    df = load_dataset()
    prepared = prepare_train_test_data(df)
    tracking_uri = f"sqlite:///{(tmp_path / 'test_mlflow.db').as_posix()}"
    eval_dir = tmp_path / "eval_reports"

    results = train_and_track_models(
        X_train=prepared["X_train"],
        X_test=prepared["X_test"],
        y_train=prepared["y_train"],
        y_test=prepared["y_test"],
        preprocessor=prepared["preprocessor"],
        tracking_uri=tracking_uri,
        experiment_name="test_set1_experiment",
        output_dir=eval_dir,
    )

    assert len(results["evaluations"]) == 2
    assert results["best_model_name"] in {"Logistic Regression", "Random Forest"}

    for ev in results["evaluations"]:
        assert ev["positive_class"] == POSITIVE_CLASS
        assert len(ev["confusion_matrix"]) == 2
        assert len(ev["confusion_matrix"][0]) == 2
        assert 0.0 <= ev["accuracy"] <= 1.0
        assert 0.0 <= ev["precision"] <= 1.0
        assert 0.0 <= ev["recall"] <= 1.0
        assert 0.0 <= ev["f1_score"] <= 1.0
        assert Path(ev["confusion_matrix_path"]).exists()
        assert Path(ev["classification_report_path"]).exists()

    best_ev = results["best_evaluation"]
    # Threshold assertions validating meaningful performance on imbalanced fail detection
    assert best_ev["recall"] >= 0.70
    assert best_ev["f1_score"] >= 0.70
    assert best_ev["accuracy"] >= 0.70

    model_file = save_best_model(results["best_pipeline"], destination=tmp_path / "best_model.joblib")
    assert model_file.exists()


def test_select_best_model_prioritizes_fail_metrics():
    mock_evals = [
        {"model_name": "ModelA", "f1_score": 0.80, "recall": 0.75, "macro_f1": 0.60, "accuracy": 0.85},
        {"model_name": "ModelB", "f1_score": 0.92, "recall": 0.90, "macro_f1": 0.70, "accuracy": 0.88},
    ]
    winner = select_best_model(mock_evals)
    assert winner["model_name"] == "ModelB"


def test_fastapi_health_and_predict_endpoints():
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "healthy"

        fail_payload = {
            "study_hours": 1,
            "attendance_pct": 52.0,
            "assignment_score": 35.0,
            "internal_marks": 30.0,
            "internet_access": "no",
        }
        resp = client.post("/predict", json=fail_payload)
        assert resp.status_code == 200
        body = resp.json()
        assert body["predicted_result"] in {"pass", "fail"}
        assert body["probabilities"] is not None
        assert abs(sum(body["probabilities"].values()) - 1.0) < 1e-2

        invalid_payload = {
            "study_hours": 5,
            "attendance_pct": 120.0,
            "assignment_score": 80.0,
            "internal_marks": 75.0,
            "internet_access": "yes",
        }
        bad_resp = client.post("/predict", json=invalid_payload)
        assert bad_resp.status_code == 422
