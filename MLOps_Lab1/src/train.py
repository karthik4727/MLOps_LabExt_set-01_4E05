"""Model training and MLflow experiment tracking for Logistic Regression and Random Forest."""

from pathlib import Path
from typing import Any

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.config import (
    BEST_MODEL_PATH,
    EVAL_REPORTS_DIR,
    EXPERIMENT_NAME,
    MLFLOW_ARTIFACT_URI,
    MLFLOW_TRACKING_URI,
    RANDOM_STATE,
)
from src.data_loader import load_dataset
from src.evaluate import (
    evaluate_model,
    save_comparison_artifacts,
    select_best_model,
)
from src.preprocessing import prepare_train_test_data


def get_candidate_models(random_state: int = RANDOM_STATE) -> dict[str, dict[str, Any]]:
    """Return candidate classifier definitions and hyperparameters."""
    return {
        "Logistic Regression": {
            "estimator": LogisticRegression(
                class_weight="balanced",
                max_iter=1000,
                C=1.0,
                solver="lbfgs",
                random_state=random_state,
            ),
            "params": {
                "model_type": "LogisticRegression",
                "class_weight": "balanced",
                "max_iter": 1000,
                "C": 1.0,
                "solver": "lbfgs",
                "random_state": random_state,
            },
        },
        "Random Forest": {
            "estimator": RandomForestClassifier(
                n_estimators=200,
                max_depth=8,
                min_samples_split=4,
                min_samples_leaf=2,
                class_weight="balanced",
                random_state=random_state,
                n_jobs=-1,
            ),
            "params": {
                "model_type": "RandomForestClassifier",
                "n_estimators": 200,
                "max_depth": 8,
                "min_samples_split": 4,
                "min_samples_leaf": 2,
                "class_weight": "balanced",
                "random_state": random_state,
            },
        },
    }


def setup_mlflow(
    tracking_uri: str = MLFLOW_TRACKING_URI,
    experiment_name: str = EXPERIMENT_NAME,
) -> str:
    """Configure local MLflow tracking URI and ensure experiment exists."""
    mlflow.set_tracking_uri(tracking_uri)
    existing = mlflow.get_experiment_by_name(experiment_name)
    if existing is None:
        exp_id = mlflow.create_experiment(
            name=experiment_name,
            artifact_location=MLFLOW_ARTIFACT_URI,
        )
    else:
        exp_id = existing.experiment_id
    mlflow.set_experiment(experiment_name)
    return exp_id


def log_evaluation_to_mlflow(eval_result: dict[str, Any]) -> None:
    """Log evaluation metrics and evaluation artifacts to the active MLflow run."""
    metrics_to_log = {
        "accuracy": eval_result["accuracy"],
        "precision": eval_result["precision"],
        "recall": eval_result["recall"],
        "f1_score": eval_result["f1_score"],
        "pass_precision": eval_result["pass_precision"],
        "pass_recall": eval_result["pass_recall"],
        "pass_f1_score": eval_result["pass_f1_score"],
        "macro_f1": eval_result["macro_f1"],
    }
    if eval_result["roc_auc"] is not None:
        metrics_to_log["roc_auc"] = eval_result["roc_auc"]
    mlflow.log_metrics(metrics_to_log)
    mlflow.log_artifact(eval_result["confusion_matrix_path"], artifact_path="evaluation")
    mlflow.log_artifact(eval_result["classification_report_path"], artifact_path="evaluation")


def log_sklearn_pipeline_to_mlflow(pipeline: Pipeline, X_train: pd.DataFrame) -> None:
    """Log a fitted scikit-learn pipeline artifact to the active MLflow run."""
    input_example = X_train.iloc[:5].astype({"study_hours": "float64"})
    mlflow.sklearn.log_model(
        sk_model=pipeline,
        name="model",
        serialization_format="cloudpickle",
        input_example=input_example,
    )


def finalize_best_run_in_mlflow(
    evaluations: list[dict[str, Any]],
    best_eval: dict[str, Any],
    best_run_id: str,
    output_dir: Path = EVAL_REPORTS_DIR,
) -> dict[str, Path]:
    """Tag the winning MLflow run and attach cross-model comparison artifacts."""
    comp_paths = save_comparison_artifacts(evaluations, best_eval, output_dir=output_dir)
    with mlflow.start_run(run_id=best_run_id):
        mlflow.set_tag("selected_best_model", "true")
        for path in comp_paths.values():
            mlflow.log_artifact(str(path), artifact_path="comparison")
    return comp_paths


def train_and_track_models(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    preprocessor: Any,
    tracking_uri: str = MLFLOW_TRACKING_URI,
    experiment_name: str = EXPERIMENT_NAME,
    output_dir: Path = EVAL_REPORTS_DIR,
) -> dict[str, Any]:
    """Train candidate models, evaluate on test set, and log runs to MLflow."""
    setup_mlflow(tracking_uri=tracking_uri, experiment_name=experiment_name)

    candidates = get_candidate_models()
    trained_pipelines: dict[str, Pipeline] = {}
    evaluations: list[dict[str, Any]] = []
    run_ids: dict[str, str] = {}

    for model_name, spec in candidates.items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", clone(preprocessor)),
                ("classifier", clone(spec["estimator"])),
            ]
        )
        run_name = model_name.lower().replace(" ", "_")

        with mlflow.start_run(run_name=run_name) as run:
            pipeline.fit(X_train, y_train)
            eval_result = evaluate_model(
                model=pipeline,
                X_test=X_test,
                y_test=y_test,
                model_name=model_name,
                output_dir=output_dir,
            )

            mlflow.log_param("model_name", model_name)
            mlflow.log_params(spec["params"])
            mlflow.log_param("train_samples", len(X_train))
            mlflow.log_param("test_samples", len(X_test))

            log_evaluation_to_mlflow(eval_result)
            log_sklearn_pipeline_to_mlflow(pipeline, X_train)

            trained_pipelines[model_name] = pipeline
            eval_result["mlflow_run_id"] = run.info.run_id
            evaluations.append(eval_result)
            run_ids[model_name] = run.info.run_id

    best_eval = select_best_model(evaluations)
    best_model_name = best_eval["model_name"]
    best_pipeline = trained_pipelines[best_model_name]
    comp_paths = finalize_best_run_in_mlflow(
        evaluations=evaluations,
        best_eval=best_eval,
        best_run_id=run_ids[best_model_name],
        output_dir=output_dir,
    )

    return {
        "trained_pipelines": trained_pipelines,
        "evaluations": evaluations,
        "best_evaluation": best_eval,
        "best_model_name": best_model_name,
        "best_pipeline": best_pipeline,
        "run_ids": run_ids,
        "comparison_artifacts": comp_paths,
    }


def save_best_model(
    pipeline: Pipeline,
    destination: Path = BEST_MODEL_PATH,
) -> Path:
    """Persist the winning preprocessing-and-model pipeline with joblib."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, destination)
    return destination


def run_training_pipeline() -> dict[str, Any]:
    """Execute full load -> preprocess -> train -> evaluate -> MLflow -> save workflow."""
    df = load_dataset()
    prepared = prepare_train_test_data(df)
    results = train_and_track_models(
        X_train=prepared["X_train"],
        X_test=prepared["X_test"],
        y_train=prepared["y_train"],
        y_test=prepared["y_test"],
        preprocessor=prepared["preprocessor"],
    )
    saved_path = save_best_model(results["best_pipeline"])
    results["saved_model_path"] = str(saved_path)
    return results


if __name__ == "__main__":
    output = run_training_pipeline()
    print("\n" + "=" * 60)
    print("MODEL EVALUATION & SELECTION SUMMARY")
    print("=" * 60)
    for ev in output["evaluations"]:
        print(
            f"\n[{ev['model_name']}] (MLflow Run ID: {ev['mlflow_run_id']})\n"
            f"  Accuracy      : {ev['accuracy']:.4f}\n"
            f"  Fail Precision: {ev['precision']:.4f}\n"
            f"  Fail Recall   : {ev['recall']:.4f}\n"
            f"  Fail F1-score : {ev['f1_score']:.4f}\n"
            f"  Pass Recall   : {ev['pass_recall']:.4f}\n"
            f"  Macro F1      : {ev['macro_f1']:.4f}\n"
            f"  ROC-AUC       : {ev['roc_auc']}\n"
            f"  Confusion Matrix (labels=['fail', 'pass']): {ev['confusion_matrix']}\n"
            f"Classification Report:\n{ev['classification_report_text']}"
        )
    print(f"Selected Best Model: {output['best_model_name']}")
    print(f"Saved Best Model To: {output['saved_model_path']}")
    print(f"MLflow Tracking URI: {MLFLOW_TRACKING_URI}")
