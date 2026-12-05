# MLOps External Lab – SET 1: Student Performance Prediction

End-to-end MLOps pipeline for predicting student academic risk (`pass` vs `fail`) on an imbalanced dataset (`set1_student_performance.csv`), prioritizing detection of students at risk of failing (`fail` positive class).

## Workflow Architecture

```mermaid
flowchart LR
    A[set1_student_performance.csv] --> B[src/data_loader.py & src/eda.py]
    B --> C[src/preprocessing.py]
    C --> D[src/train.py]
    D --> E[src/evaluate.py]
    D --> F[(MLflow Local Tracking)]
    E --> G[models/best_model.joblib]
    H[src/pipeline.py] --> B
    G --> I[api/main.py]
    I --> J[Docker Container]
    K[tests/ + .github/workflows/mlops-ci.yml] --> C
```

## Project Structure

```text
MLOps_Lab1/
├── set1_student_performance.csv
├── src/
│   ├── config.py
│   ├── data_loader.py
│   ├── eda.py
│   ├── preprocessing.py
│   ├── train.py
│   ├── evaluate.py
│   └── pipeline.py
├── api/
│   └── main.py
├── models/
│   └── best_model.joblib
├── reports/
├── tests/
├── .github/workflows/mlops-ci.yml
├── Dockerfile
├── .dockerignore
├── requirements.txt
└── README.md
```

## Setup & Execution (Python 3.12)

Install dependencies:

```bash
pip install -r requirements.txt
```

### 1. Exploratory Data Analysis

```bash
python -m src.data_loader
python -m src.eda
```

### 2. Model Training & MLflow Tracking

```bash
python -m src.train
mlflow ui --backend-store-uri sqlite:///mlflow.db --host 0.0.0.0 --port 5000
```

### 3. Pipeline Orchestration

```bash
python -m src.pipeline
```

### 4. Testing

```bash
python -m compileall -q src api tests
pytest -v
```

### 5. FastAPI and Docker

```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000
docker build -t student-performance-api:latest .
docker run -d --name student-api -p 8000:8000 student-performance-api:latest
```

API endpoints: `/` (demo UI), `/health`, `/predict`, and `/docs`.

## Evaluation Summary

The supplied evaluation report selects Random Forest using fail-class F1, fail-class recall, macro F1, and accuracy. The reported Random Forest metrics are accuracy 0.87, fail precision 0.9444, fail recall 0.9140, fail F1 0.9290, macro F1 0.5821, and ROC-AUC 0.7220.
