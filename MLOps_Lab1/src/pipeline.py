"""Prefect MLOps orchestration pipeline for SET 1 Student Performance Prediction."""

from pathlib import Path
from typing import Any

import mlflow
import pandas as pd
from prefect import flow, get_run_logger, task
from sklearn.base import clone
from sklearn.pipeline import Pipeline

from src.config import BEST_MODEL_PATH, DATA_PATH, EVAL_REPORTS_DIR
from src.data_loader import inspect_dataset, load_dataset
from src.evaluate import evaluate_model, select_best_model
from src.preprocessing import prepare_train_test_data
from src.train import (
    finalize_best_run_in_mlflow,
    get_candidate_models,
    log_evaluation_to_mlflow,
    log_sklearn_pipeline_to_mlflow,
    save_best_model,
    setup_mlflow,
)


@task(name="load_data_task", retries=1)
def load_data_task(filepath: Path | str = DATA_PATH) -> pd.DataFrame:
    """Prefect task 1: Load and validate the student performance dataset."""
    logger = get_run_logger()
    df = load_dataset(filepath)
    summary = inspect_dataset(df)
    logger.info(
        f"Loaded dataset with shape={summary['shape']}, "
        f"duplicates={summary['duplicate_rows']}, "
        f"classes={summary['class_counts']}"
    )
    return df


@task(name="preprocess_data_task")
def preprocess_data_task(df: pd.DataFrame) -> dict[str, Any]:
    """Prefect task 2: Perform stratified split and build preprocessing pipeline."""
    logger = get_run_logger()
    prepared = prepare_train_test_data(df)
    logger.info(
        f"Preprocessed dataset: X_train={prepared['X_train'].shape}, "
        f"X_test={prepared['X_test'].shape}"
    )
    return prepared


@task(name="train_models_task")
def train_models_task(prepared_data: dict[str, Any]) -> dict[str, Any]:
    """Prefect task 3: Train Logistic Regression and Random Forest pipelines and log to MLflow."""
    logger = get_run_logger()
    setup_mlflow()

    X_train = prepared_data["X_train"]
    y_train = prepared_data["y_train"]
    preprocessor = prepared_data["preprocessor"]

    candidates = get_candidate_models()
    trained_models: dict[str, Pipeline] = {}
    run_ids: dict[str, str] = {}

    for model_name, spec in candidates.items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", clone(preprocessor)),
                ("classifier", clone(spec["estimator"])),
            ]
        )
        run_name = f"prefect_{model_name.lower().replace(' ', '_')}"
        with mlflow.start_run(run_name=run_name) as run:
            pipeline.fit(X_train, y_train)
            mlflow.log_param("model_name", model_name)
            mlflow.log_param("orchestrator", "prefect")
            mlflow.log_param("train_samples", len(X_train))
            mlflow.log_param("test_samples", len(prepared_data["X_test"]))
            mlflow.log_params(spec["params"])
            log_sklearn_pipeline_to_mlflow(pipeline, X_train)
            trained_models[model_name] = pipeline
            run_ids[model_name] = run.info.run_id
            logger.info(f"Trained {model_name} (MLflow run_id={run.info.run_id})")

    return {
        "trained_models": trained_models,
        "run_ids": run_ids,
        "X_test": prepared_data["X_test"],
        "y_test": prepared_data["y_test"],
    }


@task(name="evaluate_models_task")
def evaluate_models_task(
    training_artifacts: dict[str, Any],
    output_dir: Path = EVAL_REPORTS_DIR,
    model_destination: Path = BEST_MODEL_PATH,
) -> dict[str, Any]:
    """Prefect task 4: Evaluate trained models, log metrics to MLflow, and save best model."""
    logger = get_run_logger()
    setup_mlflow()

    trained_models = training_artifacts["trained_models"]
    run_ids = training_artifacts["run_ids"]
    X_test = training_artifacts["X_test"]
    y_test = training_artifacts["y_test"]

    evaluations: list[dict[str, Any]] = []
    for model_name, pipeline in trained_models.items():
        eval_result = evaluate_model(
            model=pipeline,
            X_test=X_test,
            y_test=y_test,
            model_name=model_name,
            output_dir=output_dir,
        )
        eval_result["mlflow_run_id"] = run_ids[model_name]

        with mlflow.start_run(run_id=run_ids[model_name]):
            log_evaluation_to_mlflow(eval_result)

        evaluations.append(eval_result)
        logger.info(
            f"Evaluated {model_name} -> Accuracy={eval_result['accuracy']:.4f}, "
            f"Fail Recall={eval_result['recall']:.4f}, Fail F1={eval_result['f1_score']:.4f}"
        )

    best_eval = select_best_model(evaluations)
    best_model_name = best_eval["model_name"]
    best_pipeline = trained_models[best_model_name]

    finalize_best_run_in_mlflow(
        evaluations=evaluations,
        best_eval=best_eval,
        best_run_id=run_ids[best_model_name],
        output_dir=output_dir,
    )

    saved_path = save_best_model(best_pipeline, destination=model_destination)
    logger.info(f"Selected best model: {best_model_name} -> saved at {saved_path}")

    return {
        "evaluations": evaluations,
        "best_model_name": best_model_name,
        "best_evaluation": best_eval,
        "saved_model_path": str(saved_path),
    }


@flow(name="student-performance-mlops-pipeline")
def student_performance_pipeline(filepath: Path | str = DATA_PATH) -> dict[str, Any]:
    """End-to-end Prefect MLOps flow: load -> preprocess -> train -> evaluate."""
    df = load_data_task(filepath)
    prepared_data = preprocess_data_task(df)
    training_artifacts = train_models_task(prepared_data)
    evaluation_results = evaluate_models_task(training_artifacts)
    return evaluation_results


if __name__ == "__main__":
    result = student_performance_pipeline()
    print("\n" + "=" * 60)
    print("PREFECT PIPELINE EXECUTION RESULTS")
    print("=" * 60)
    for ev in result["evaluations"]:
        print(
            f"- {ev['model_name']}: "
            f"Accuracy={ev['accuracy']:.4f}, "
            f"Fail Precision={ev['precision']:.4f}, "
            f"Fail Recall={ev['recall']:.4f}, "
            f"Fail F1={ev['f1_score']:.4f}, "
            f"Pass Recall={ev['pass_recall']:.4f}, "
            f"ROC-AUC={ev['roc_auc']}"
        )
    print(f"\nBest Model Selected: {result['best_model_name']}")
    print(f"Saved Best Model: {result['saved_model_path']}")
