"""Model evaluation, visualization, and best-model selection utilities."""

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.config import (
    CLASS_ORDER,
    EVAL_REPORTS_DIR,
    NEGATIVE_CLASS,
    POSITIVE_CLASS,
)


def _slugify(name: str) -> str:
    return name.strip().lower().replace(" ", "_")


def _save_confusion_matrix_plot(
    cm: Any,
    model_name: str,
    output_path: Path,
) -> None:
    """Render and save a labeled confusion matrix heatmap."""
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASS_ORDER,
        yticklabels=CLASS_ORDER,
        cbar=False,
        annot_kws={"size": 13, "weight": "bold"},
        ax=ax,
    )
    ax.set_title(f"Confusion Matrix - {model_name}\n(Positive Class: '{POSITIVE_CLASS}')")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def evaluate_model(
    model: Any,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    model_name: str,
    output_dir: Path = EVAL_REPORTS_DIR,
) -> dict[str, Any]:
    """Evaluate a trained classifier pipeline using 'fail' as the positive class."""
    output_dir.mkdir(parents=True, exist_ok=True)
    slug = _slugify(model_name)

    y_pred = model.predict(X_test)
    roc_auc = None
    if hasattr(model, "predict_proba") and hasattr(model, "classes_"):
        classes = list(model.classes_)
        if POSITIVE_CLASS in classes:
            pos_idx = classes.index(POSITIVE_CLASS)
            y_prob_pos = model.predict_proba(X_test)[:, pos_idx]
            y_true_bin = (y_test == POSITIVE_CLASS).astype(int)
            roc_auc = float(roc_auc_score(y_true_bin, y_prob_pos))

    acc = float(accuracy_score(y_test, y_pred))
    fail_prec = float(
        precision_score(y_test, y_pred, pos_label=POSITIVE_CLASS, zero_division=0)
    )
    fail_rec = float(
        recall_score(y_test, y_pred, pos_label=POSITIVE_CLASS, zero_division=0)
    )
    fail_f1 = float(
        f1_score(y_test, y_pred, pos_label=POSITIVE_CLASS, zero_division=0)
    )
    pass_prec = float(
        precision_score(y_test, y_pred, pos_label=NEGATIVE_CLASS, zero_division=0)
    )
    pass_rec = float(
        recall_score(y_test, y_pred, pos_label=NEGATIVE_CLASS, zero_division=0)
    )
    pass_f1 = float(
        f1_score(y_test, y_pred, pos_label=NEGATIVE_CLASS, zero_division=0)
    )
    macro_f1 = float(f1_score(y_test, y_pred, average="macro", zero_division=0))

    cm = confusion_matrix(y_test, y_pred, labels=CLASS_ORDER)
    report_txt = classification_report(
        y_test, y_pred, labels=CLASS_ORDER, zero_division=0
    )
    report_dict = classification_report(
        y_test, y_pred, labels=CLASS_ORDER, output_dict=True, zero_division=0
    )

    cm_path = output_dir / f"confusion_matrix_{slug}.png"
    _save_confusion_matrix_plot(cm, model_name, cm_path)

    report_path = output_dir / f"classification_report_{slug}.txt"
    report_path.write_text(
        f"Model: {model_name}\nPositive Class: {POSITIVE_CLASS}\n\n{report_txt}\n"
        f"Confusion Matrix (rows=true {CLASS_ORDER}, cols=pred {CLASS_ORDER}):\n{cm}\n",
        encoding="utf-8",
    )

    return {
        "model_name": model_name,
        "positive_class": POSITIVE_CLASS,
        "accuracy": round(acc, 4),
        "precision": round(fail_prec, 4),
        "recall": round(fail_rec, 4),
        "f1_score": round(fail_f1, 4),
        "pass_precision": round(pass_prec, 4),
        "pass_recall": round(pass_rec, 4),
        "pass_f1_score": round(pass_f1, 4),
        "macro_f1": round(macro_f1, 4),
        "roc_auc": round(roc_auc, 4) if roc_auc is not None else None,
        "confusion_matrix": cm.tolist(),
        "classification_report_text": report_txt,
        "classification_report_dict": report_dict,
        "confusion_matrix_path": str(cm_path),
        "classification_report_path": str(report_path),
    }


def select_best_model(evaluations: list[dict[str, Any]]) -> dict[str, Any]:
    """Select best model prioritizing fail-class F1-score, fail-class recall, and macro F1."""
    if not evaluations:
        raise ValueError("Cannot select best model from an empty evaluation list.")

    return max(
        evaluations,
        key=lambda item: (
            item["f1_score"],
            item["recall"],
            item["macro_f1"],
            item["accuracy"],
        ),
    )


def save_comparison_artifacts(
    evaluations: list[dict[str, Any]],
    best_eval: dict[str, Any],
    output_dir: Path = EVAL_REPORTS_DIR,
) -> dict[str, Path]:
    """Persist model comparison CSV, bar chart, and full evaluation JSON."""
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = [
        {
            "model_name": e["model_name"],
            "accuracy": e["accuracy"],
            "fail_precision": e["precision"],
            "fail_recall": e["recall"],
            "fail_f1_score": e["f1_score"],
            "pass_recall": e["pass_recall"],
            "macro_f1": e["macro_f1"],
            "roc_auc": e["roc_auc"],
            "selected": e["model_name"] == best_eval["model_name"],
        }
        for e in evaluations
    ]
    df_comp = pd.DataFrame(rows)
    csv_path = output_dir / "model_comparison.csv"
    df_comp.to_csv(csv_path, index=False)

    # Plot comparison bar chart
    metric_cols = ["accuracy", "fail_precision", "fail_recall", "fail_f1_score", "macro_f1"]
    melted = df_comp.melt(
        id_vars="model_name",
        value_vars=metric_cols,
        var_name="Metric",
        value_name="Score",
    )
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(data=melted, x="Metric", y="Score", hue="model_name", ax=ax)
    ax.set_ylim(0, 1.08)
    ax.set_title("Model Comparison (Positive Class = 'fail')")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=8, padding=2)
    fig.tight_layout()
    chart_path = output_dir / "model_comparison.png"
    fig.savefig(chart_path, dpi=150)
    plt.close(fig)

    summary_payload = {
        "best_model": best_eval["model_name"],
        "selection_criteria": "fail_class f1_score, fail_class recall, macro_f1, accuracy",
        "models": [
            {
                k: v
                for k, v in e.items()
                if k not in {"classification_report_text", "classification_report_dict"}
            }
            for e in evaluations
        ],
    }
    json_path = output_dir / "evaluation_summary.json"
    json_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    return {
        "csv": csv_path,
        "chart": chart_path,
        "json": json_path,
    }


def validate_evaluation_gates(
    summary_path: Path = EVAL_REPORTS_DIR / "evaluation_summary.json",
    model_path: Path = Path(__file__).resolve().parent.parent / "models" / "best_model.joblib",
    min_fail_recall: float = 0.70,
    min_fail_f1: float = 0.70,
    min_accuracy: float = 0.70,
) -> dict[str, Any]:
    """Validate saved evaluation metrics and model artifact against CI quality gates."""
    if not summary_path.exists():
        raise FileNotFoundError(f"Evaluation summary not found: {summary_path}")
    if not model_path.exists():
        raise FileNotFoundError(f"Best model artifact not found: {model_path}")

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    best_name = summary["best_model"]
    best = next(m for m in summary["models"] if m["model_name"] == best_name)

    assert best["recall"] >= min_fail_recall, f"Fail recall too low: {best['recall']}"
    assert best["f1_score"] >= min_fail_f1, f"Fail F1-score too low: {best['f1_score']}"
    assert best["accuracy"] >= min_accuracy, f"Accuracy too low: {best['accuracy']}"
    return best


if __name__ == "__main__":
    best_metrics = validate_evaluation_gates()
    print("Model evaluation metric gates passed:")
    print(json.dumps(best_metrics, indent=2))

