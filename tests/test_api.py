from fastapi.testclient import TestClient
from sklearn.datasets import load_iris
from api.main import app

client = TestClient(app)


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_train_endpoint():
    iris = load_iris(as_frame=True)
    df = iris.frame.head(60)
    payload = {
        "records": df.to_dict(orient="records"),
        "target_column": "target",
        "task_type": "classification",
        "test_size": 0.2,
    }
    response = client.post("/train", json=payload)
    assert response.status_code == 200
    body = response.json()
    assert body["task_type"] == "classification"
    assert "leaderboard" in body
    assert len(body["leaderboard"]) == 3