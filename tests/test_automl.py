import pandas as pd
from sklearn.datasets import load_breast_cancer, make_regression
from src.engine.automl import run_automl_pipeline


def test_automl_classification():
    data = load_breast_cancer(as_frame=True)
    df = data.frame.head(120)
    res = run_automl_pipeline(df, target_col="target", task_type="auto")

    assert res["task_type"] == "classification"
    assert len(res["leaderboard"]) == 3
    assert res["best_score"] > 0.7
    assert len(res["feature_importances"]) > 0


def test_automl_regression():
    X, y = make_regression(n_samples=100, n_features=5, noise=0.1, random_state=42)
    df = pd.DataFrame(X, columns=[f"f_{i}" for i in range(5)])
    df["price"] = y

    res = run_automl_pipeline(df, target_col="price", task_type="auto")
    assert res["task_type"] == "regression"
    assert len(res["leaderboard"]) == 3
    assert res["best_score"] > 0.8