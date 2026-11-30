import time
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def detect_task_type(series: pd.Series) -> str:
    """Automatically infer whether target column represents classification or regression."""
    if pd.api.types.is_object_dtype(series) or pd.api.types.is_categorical_dtype(series) or pd.api.types.is_bool_dtype(series):
        return "classification"
    unique_count = series.nunique(dropna=True)
    if unique_count <= 15 and pd.api.types.is_integer_dtype(series):
        return "classification"
    return "regression"


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Build leak-free numeric and categorical preprocessing pipelines."""
    num_cols = X.select_dtypes(include=["number"]).columns.tolist()
    cat_cols = X.select_dtypes(exclude=["number"]).columns.tolist()

    num_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", num_pipeline, num_cols),
            ("cat", cat_pipeline, cat_cols),
        ]
    )


def run_automl_pipeline(
    df: pd.DataFrame,
    target_col: str,
    task_type: str = "auto",
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict:
    """
    Trains and benchmarks multiple candidate models on a tabular dataset,
    returning a ranked leaderboard, best model artifact, and feature importances.
    """
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in dataset.")

    clean_df = df.dropna(subset=[target_col]).copy()
    if len(clean_df) < 10:
        raise ValueError("Dataset must contain at least 10 valid rows after dropping missing targets.")

    X = clean_df.drop(columns=[target_col])
    y = clean_df[target_col]

    resolved_task = detect_task_type(y) if task_type == "auto" else task_type
    stratify = y if (resolved_task == "classification" and y.value_counts().min() >= 2) else None

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=stratify
    )

    if resolved_task == "classification":
        candidates = {
            "Random Forest Classifier": RandomForestClassifier(n_estimators=120, random_state=random_state),
            "Gradient Boosting Classifier": GradientBoostingClassifier(random_state=random_state),
            "Logistic Regression": LogisticRegression(max_iter=1000, random_state=random_state),
        }
        primary_metric = "F1 Score"
    else:
        candidates = {
            "Random Forest Regressor": RandomForestRegressor(n_estimators=120, random_state=random_state),
            "Gradient Boosting Regressor": GradientBoostingRegressor(random_state=random_state),
            "Ridge Regression": Ridge(random_state=random_state),
        }
        primary_metric = "R2 Score"

    leaderboard = []
    trained_pipelines = {}

    for model_name, estimator in candidates.items():
        start_time = time.perf_counter()
        preprocessor = build_preprocessor(X_train)
        pipe = Pipeline(steps=[("preprocessor", preprocessor), ("model", estimator)])
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        elapsed_ms = round((time.perf_counter() - start_time) * 1000, 2)

        if resolved_task == "classification":
            acc = round(float(accuracy_score(y_test, preds)), 4)
            f1 = round(float(f1_score(y_test, preds, average="weighted", zero_division=0)), 4)
            leaderboard.append(
                {
                    "Model": model_name,
                    "Primary Score": f1,
                    "Accuracy": acc,
                    "F1 (Weighted)": f1,
                    "Train Time (ms)": elapsed_ms,
                }
            )
        else:
            r2 = round(float(r2_score(y_test, preds)), 4)
            rmse = round(float(root_mean_squared_error(y_test, preds)), 4)
            mae = round(float(mean_absolute_error(y_test, preds)), 4)
            leaderboard.append(
                {
                    "Model": model_name,
                    "Primary Score": r2,
                    "R2 Score": r2,
                    "RMSE": rmse,
                    "MAE": mae,
                    "Train Time (ms)": elapsed_ms,
                }
            )

        trained_pipelines[model_name] = pipe

    leaderboard.sort(key=lambda row: row["Primary Score"], reverse=True)
    best_model_name = leaderboard[0]["Model"]
    best_pipeline = trained_pipelines[best_model_name]

    # Extract feature importances if supported by the winning model
    feature_importances = []
    try:
        feature_names = best_pipeline.named_steps["preprocessor"].get_feature_names_out()
        model_step = best_pipeline.named_steps["model"]
        if hasattr(model_step, "feature_importances_"):
            scores = model_step.feature_importances_
        elif hasattr(model_step, "coef_"):
            coef = np.asarray(model_step.coef_)
            scores = np.mean(np.abs(coef), axis=0) if coef.ndim > 1 else np.abs(coef)
        else:
            scores = []

        if len(scores) == len(feature_names):
            paired = sorted(zip(feature_names, scores), key=lambda x: x[1], reverse=True)[:10]
            feature_importances = [
                {"Feature": name.replace("num__", "").replace("cat__", ""), "Importance": round(float(val), 4)}
                for name, val in paired
            ]
    except Exception:
        feature_importances = []

    return {
        "task_type": resolved_task,
        "primary_metric": primary_metric,
        "best_model": best_model_name,
        "best_score": leaderboard[0]["Primary Score"],
        "rows_used": len(clean_df),
        "features_count": X.shape[1],
        "leaderboard": leaderboard,
        "feature_importances": feature_importances,
        "best_pipeline": best_pipeline,
    }