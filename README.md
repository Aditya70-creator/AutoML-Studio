# ⚡ AutoML Studio — Automated Tabular ML & Model Leaderboard

<div align="center">

  <img src="./assets/automl-banner.svg" alt="AutoML Studio Banner" width="100%" />

  <br/><br/>

  <a href="https://automl-studio-tkefvak8qjyxgr6kggu8en.streamlit.app/" target="_blank">
    <img src="https://img.shields.io/badge/🚀_Launch_Live_Platform-Streamlit_Cloud-00E7FF?style=for-the-badge&logo=streamlit&logoColor=white" alt="Launch AutoML Studio Live Platform" />
  </a>

  <br/><br/>

  ![CI Pipeline](https://github.com/Aditya70-creator/AutoML-Studio/actions/workflows/ci.yml/badge.svg)
  ![Keep Alive](https://github.com/Aditya70-creator/AutoML-Studio/actions/workflows/keep_alive.yml/badge.svg)
  ![Python](https://img.shields.io/badge/Python-3.11-38bdf8?style=flat-square&logo=python&logoColor=white)
  ![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-AutoML_Pipelines-f7931e?style=flat-square&logo=scikitlearn&logoColor=white)
  ![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white)
  ![Streamlit](https://img.shields.io/badge/UI-Streamlit-ff4b4b?style=flat-square&logo=streamlit&logoColor=white)
  ![Pytest](https://img.shields.io/badge/Tests-Pytest_Verified-10b981?style=flat-square&logo=pytest&logoColor=white)
  ![License](https://img.shields.io/badge/License-MIT-34d399?style=flat-square)

</div>

---

## 🌐 Live Interactive Deployment

Explore AutoML Studio through its live web application deployed on Streamlit Cloud.

**[🚀 Launch AutoML Studio Live Platform](https://automl-studio-tkefvak8qjyxgr6kggu8en.streamlit.app/)**

Upload any tabular CSV dataset or test built-in classification and regression benchmarks to automatically preprocess features, compare candidate estimators on a live leaderboard, inspect feature importances, and export trained `.joblib` model artifacts.

> **Note:** The live Streamlit Cloud application provides the interactive AutoML Studio workspace, while the FastAPI service exposes REST endpoints (`/train` and `/health`) for programmatic model training.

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

### 4. ⚡ FastAPI Service & Continuous Availability
- **`GET /health`:** Service readiness endpoint.
- **`POST /train`:** Pydantic-validated endpoint accepting JSON records, target column, and split configuration to return ranked benchmark metrics.
- **GitHub Actions CI & 24x7 Keep-Alive:** Runs automated Pytest suites across both classification and regression pipelines on every push, while a scheduled workflow pings the deployed Streamlit instance every 6 hours to prevent hibernation.

---

## 📊 Evaluation & Benchmark Metrics

| Task Type | Metric | Purpose |
|---|---|---|
| **Classification** | **Weighted F1 Score** | Primary ranking metric balancing precision and recall across classes. |
| **Classification** | **Accuracy** | Overall proportion of correctly classified validation samples. |
| **Regression** | **R2 Score** | Primary ranking metric measuring explained target variance. |
| **Regression** | **RMSE & MAE** | Measures prediction error magnitude in target units. |
| **System** | **Train Time (ms)** | Tracks per-estimator preprocessing and fitting latency. |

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
| Testing & CI | Pytest, HTTPX, GitHub Actions | Automated validation & 24x7 keep-alive automation |

---

## 📂 Repository Structure

```text
AutoML-Studio/
├── .github/
│   └── workflows/
│       ├── ci.yml                # Automated Pytest CI pipeline
│       └── keep_alive.yml        # Scheduled 24x7 Streamlit Cloud keep-alive workflow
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

## 🗺️ Engineering Roadmap

- [x] Automatic classification vs. regression task inference (`src/engine/automl.py`)
- [x] Leak-free `ColumnTransformer` preprocessing for numeric and categorical features
- [x] Multi-model training and ranked leaderboard benchmarking
- [x] Model-agnostic top-10 feature importance extraction
- [x] FastAPI `/train` and `/health` REST endpoints (`api/main.py`)
- [x] Automated Pytest CI suite (`tests/test_automl.py`, `tests/test_api.py`)
- [x] Interactive dark-neon Streamlit Studio UI with `.joblib` artifact export (`app/dashboard.py`)
- [x] Live deployment on Streamlit Cloud with 24x7 GitHub Actions keep-alive workflow

---

## 📄 License

This project is licensed under the **MIT License**.

---

## 👨‍💻 Author

**Aditya Mitra**

- **GitHub:** [@Aditya70-creator](https://github.com/Aditya70-creator)
- **Repository:** [AutoML-Studio](https://github.com/Aditya70-creator/AutoML-Studio)
- **Live Application:** [AutoML Studio on Streamlit Cloud](https://automl-studio-tkefvak8qjyxgr6kggu8en.streamlit.app/)

---

<div align="center">

  **AutoML Studio**

  *Automated tabular preprocessing, multi-model benchmarking, and production artifact generation.*

</div>
