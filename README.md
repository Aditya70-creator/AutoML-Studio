# ⚡ AutoML Studio — Automated Tabular ML & Model Leaderboard

<div align="center">

  <img src="./assets/automl-banner.svg" alt="AutoML Studio Banner" width="100%" />

  <br/><br/>

  ![CI Pipeline](https://github.com/Aditya70-creator/AutoML-Studio/actions/workflows/ci.yml/badge.svg)
  ![Python](https://img.shields.io/badge/Python-3.11-38bdf8?style=flat-square&logo=python&logoColor=white)
  ![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-AutoML_Pipelines-f7931e?style=flat-square&logo=scikitlearn&logoColor=white)
  ![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white)
  ![Streamlit](https://img.shields.io/badge/UI-Streamlit-ff4b4b?style=flat-square&logo=streamlit&logoColor=white)
  ![Pytest](https://img.shields.io/badge/Tests-Pytest_Verified-10b981?style=flat-square&logo=pytest&logoColor=white)
  ![License](https://img.shields.io/badge/License-MIT-34d399?style=flat-square)

</div>

---

## 📌 Overview

**AutoML Studio** is an end-to-end automated machine learning platform for tabular datasets built with **Scikit-Learn**, **FastAPI**, and **Streamlit**.

Given any structured CSV dataset or JSON payload, AutoML Studio automatically infers whether the task is supervised **classification** or **regression**, constructs leak-free numerical and categorical preprocessing pipelines, trains and benchmarks multiple candidate estimators, ranks models on a live leaderboard, extracts feature importances, and exports the winning serialized pipeline as a downloadable `.joblib` artifact.

### 🎯 Core Objectives

- Automatically infer problem types (`classification` vs `regression`) from target column distributions.
- Construct leak-free `ColumnTransformer` preprocessing pipelines fitted strictly on training splits.
- Benchmark ensemble and linear baselines side by side with latency tracking.
- Surface top predictive drivers via model-agnostic feature importance extraction.
- Expose training workflows through both a dark-neon Streamlit Studio UI and a schema-validated FastAPI REST endpoint.

---

## 🏗️ End-to-End Pipeline & Architecture

<div align="center">

  <img src="./assets/automl-pipeline.svg" alt="AutoML Studio Pipeline" width="100%" />

</div>

### System Workflow

```mermaid
flowchart TD
    A["Tabular CSV / JSON Records"] --> B["Automatic Task Type Detection"]
    B --> C["Leak-Free Train / Validation Split"]
    C --> D["ColumnTransformer Preprocessing"]
    D --> E["Numeric: Median Imputer + StandardScaler"]
    D --> F["Categorical: Mode Imputer + OneHotEncoder"]
    E --> G["Multi-Model Training Arena"]
    F --> G
    G --> H["Ranked Model Leaderboard"]
    G --> I["Feature Importance Extractor"]
    H --> J["Streamlit Interactive Studio & .joblib Export"]
    H --> K["FastAPI /train REST Endpoint"]

    style A fill:#0f172a,stroke:#38bdf8,stroke-width:2px,color:#ffffff
    style B fill:#0f172a,stroke:#3b82f6,stroke-width:2px,color:#ffffff
    style C fill:#1e1b4b,stroke:#818cf8,stroke-width:2px,color:#ffffff
    style D fill:#1e1b4b,stroke:#818cf8,stroke-width:2px,color:#ffffff
    style E fill:#0f172a,stroke:#38bdf8,stroke-width:1.5px,color:#ffffff
    style F fill:#0f172a,stroke:#38bdf8,stroke-width:1.5px,color:#ffffff
    style G fill:#78350f,stroke:#fbbf24,stroke-width:2px,color:#ffffff
    style H fill:#064e3b,stroke:#34d399,stroke-width:2px,color:#ffffff
    style I fill:#064e3b,stroke:#10b981,stroke-width:2px,color:#ffffff
    style J fill:#064e3b,stroke:#34d399,stroke-width:2px,color:#ffffff
    style K fill:#1e1b4b,stroke:#c084fc,stroke-width:2px,color:#ffffff
```

---

## 🔧 Core Engineering Capabilities

### 1. 🧠 Automated Task Inference & Leak-Free Preprocessing
- **Task Inference (`detect_task_type`):** Inspects target data types and cardinality to automatically select classification or regression workflows (with manual override support).
- **Leak-Free `ColumnTransformer`:** Fits median imputation and `StandardScaler` on numeric columns, and most-frequent imputation with unknown-safe `OneHotEncoder` on categorical columns exclusively on training partitions.

### 2. 🏆 Multi-Model Benchmarking Leaderboard
- **Classification Suite:** Benchmarks `Random Forest Classifier`, `Gradient Boosting Classifier`, and `Logistic Regression` across weighted **F1 Score**, **Accuracy**, and **Training Latency (ms)**.
- **Regression Suite:** Benchmarks `Random Forest Regressor`, `Gradient Boosting Regressor`, and `Ridge Regression` across **R2 Score**, **RMSE**, **MAE**, and **Training Latency (ms)**.

### 3. 🔍 Feature Importance & Exportable `.joblib` Artifacts
- Automatically extracts the top 10 most influential features from tree-based `feature_importances_` or linear `coef_` weights.
- Bundles the winning preprocessor and estimator into a single Scikit-Learn `Pipeline` ready for one-click `.joblib` download and production inference.

### 4. ⚡ FastAPI Service & Automated Pytest CI
- **`GET /health`:** Service readiness endpoint.
- **`POST /train`:** Pydantic-validated endpoint accepting JSON records, target column, and split configuration to return ranked benchmark metrics.
- **GitHub Actions CI:** Runs automated Pytest suites across both classification and regression pipelines on every push.

---

## 🧰 Technology Stack

| Component | Technology | Purpose |
|---|---|---|
| Programming Language | Python 3.11 | Core AutoML engine and services |
| Machine Learning | Scikit-Learn, NumPy, SciPy | Preprocessing pipelines, estimators, and metrics |
| Data Processing | Pandas | Tabular ingestion and schema inspection |
| Web Studio UI | Streamlit | Interactive dark-neon no-code training dashboard |
| Visualization | Plotly | Feature importance bar charts |
| Backend API | FastAPI, Uvicorn, Pydantic | RESTful AutoML training endpoints |
| Serialization | Joblib | Exportable end-to-end model artifacts |
| Testing & CI | Pytest, HTTPX, GitHub Actions | Automated unit and endpoint validation |

---

## 📂 Repository Structure

```text
AutoML-Studio/
├── .github/
│   └── workflows/
│       └── ci.yml                # Automated Pytest CI pipeline
├── .streamlit/
│   └── config.toml               # Dark-neon UI theme configuration
├── api/
│   └── main.py                   # FastAPI service (/health and /train)
├── app/
│   └── dashboard.py              # Interactive Streamlit AutoML Studio UI
├── assets/
│   ├── automl-banner.svg         # Animated hero banner SVG
│   └── automl-pipeline.svg       # End-to-end architecture pipeline SVG
├── src/
│   └── engine/
│       └── automl.py             # Task detection, preprocessing & benchmarking engine
├── tests/
│   ├── test_api.py               # FastAPI endpoint tests
│   └── test_automl.py            # Classification & regression AutoML tests
├── .gitignore
├── requirements.txt
└── README.md
```

---

## 💻 Local Setup & Execution

### 1. Clone the Repository

```powershell
git clone [https://github.com/Aditya70-creator/AutoML-Studio.git](https://github.com/Aditya70-creator/AutoML-Studio.git)
cd AutoML-Studio
```

### 2. Create and Activate Virtual Environment

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Run Automated Pytest Suite

```powershell
$env:PYTHONPATH="."
pytest -v
```

### 5. Launch the Streamlit Studio Dashboard

```powershell
streamlit run app/dashboard.py
```

### 6. Run the FastAPI Server (Optional)

```powershell
uvicorn api.main:app --reload --port 8000
```

---

## 📄 License

This project is licensed under the **MIT License**.

---

## 👨‍💻 Author

**Aditya Mitra**

- **GitHub:** [@Aditya70-creator](https://github.com/Aditya70-creator)
- **Repository:** [AutoML-Studio](https://github.com/Aditya70-creator/AutoML-Studio)

---

<div align="center">

  **AutoML Studio**

  *Automated tabular preprocessing, multi-model benchmarking, and production artifact generation.*

</div>