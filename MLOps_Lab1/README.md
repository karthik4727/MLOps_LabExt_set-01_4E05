# MLOps External Lab – SET 1: Student Performance Prediction

End-to-end MLOps pipeline for predicting student academic risk (`pass` vs `fail`) on an imbalanced dataset (`set1_student_performance.csv`), prioritizing detection of students at risk of failing (`fail` positive class).

## Workflow Architecture

```mermaid
flowchart LR
    A[set1_student_performance.csv] --> B[src/data_loader.py & src/eda.py]
    B --> C[src/preprocessing.py<br/>Impute + Scale + OHE + Stratified Split]
    C --> D[src/train.py<br/>Logistic Regression & Random Forest<br/>class_weight='balanced']
    D --> E[src/evaluate.py<br/>Fail-Class Precision, Recall, F1, CM]
    D --> F[(MLflow Local Tracking<br/>mlflow.db + mlruns/)]
    E --> G[models/best_model.joblib]
    H[src/pipeline.py<br/>Prefect Flow] --> B
    G --> I[api/main.py<br/>FastAPI /health & /predict]
    I --> J[Docker Container<br/>Port 8000]
    K[tests/ + .github/workflows/mlops-ci.yml] --> C
    K --> D
```

## Project Structure

```text
MLOps_Lab1/
├── set1_student_performance.csv
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data_loader.py
│   ├── eda.py
│   ├── preprocessing.py
│   ├── train.py
│   ├── evaluate.py
│   └── pipeline.py
├── api/
│   ├── __init__.py
│   └── main.py
├── models/
│   └── best_model.joblib
├── reports/
│   ├── eda/
│   └── evaluation/
├── tests/
│   ├── __init__.py
│   ├── test_preprocessing.py
│   └── test_training.py
├── .github/
│   └── workflows/
│       └── mlops-ci.yml
├── Dockerfile
├── .dockerignore
├── requirements.txt
└── README.md
```

## Setup & Execution (Ubuntu WSL 2 + Conda `mlops` / Python 3.12)

Activate the `mlops` Conda environment inside Ubuntu WSL 2:

```bash
conda activate mlops
cd /mnt/c/Users/dhanu/Desktop/MLOps_Lab1
```

### 1. Exploratory Data Analysis (Task 1)

```bash
python -m src.data_loader
python -m src.eda
```

Outputs are saved in `reports/eda/`.

### 2. Model Training & MLflow Experiment Tracking (Task 1 & Task 2)

```bash
python -m src.train
```

Launch the local MLflow Tracking UI in your browser:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --host 0.0.0.0 --port 5000
```

Then open `http://localhost:5000` in your browser.

### 3. Prefect Pipeline Orchestration (Task 3)

```bash
python -m src.pipeline
```

### 4. Automated Testing & CI (Task 4)

```bash
python -m compileall -q src api tests
pytest -v
```

### 5. FastAPI Serving & Docker Deployment (Task 5)

Run FastAPI locally:

```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

Build and run via Docker:

```bash
docker build -t student-performance-api:latest .
docker run -d --name student-api -p 8000:8000 student-performance-api:latest
```

Test endpoints:

```bash
curl http://localhost:8000/health
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"study_hours": 2, "attendance_pct": 54.0, "assignment_score": 40.0, "internal_marks": 35.0, "internet_access": "no"}'
```

## Observed Evaluation Summary (Test Set, `n=100`, Positive Class = `fail`)

| Model | Accuracy | Fail Precision | Fail Recall | Fail F1-Score | Pass Recall | Macro F1 | ROC-AUC | Selected |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| Logistic Regression (`class_weight='balanced'`) | 0.7300 | 0.9714 | 0.7312 | 0.8344 | 0.7143 | 0.5523 | 0.7573 | No |
| Random Forest (`class_weight='balanced'`) | 0.8700 | 0.9444 | 0.9140 | 0.9290 | 0.2857 | 0.5821 | 0.7220 | Yes |

Selected Model: **Random Forest** (`models/best_model.joblib`) due to superior `fail`-class recall (`0.9140`, catching 85/93 at-risk failing students) and `fail`-class F1-score (`0.9290`).
