from fastapi.testclient import TestClient

from app.main import app, classifier
from scripts.train_model import train


def test_predict_endpoint_returns_category_and_confidence(tmp_path) -> None:
    model_path = tmp_path / "invoice_classifier.joblib"
    train(model_path=model_path)
    classifier.model_path = model_path
    classifier.load(force=True)

    client = TestClient(app)
    response = client.post(
        "/predict",
        json={"text": "AWS monthly cloud hosting bill"},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["category"] == "Cloud/Software"
    assert 0 <= payload["confidence"] <= 1
    assert payload["top_predictions"][0]["category"] == "Cloud/Software"


def test_predict_endpoint_rejects_blank_text() -> None:
    client = TestClient(app)
    response = client.post("/predict", json={"text": "   "})

    assert response.status_code == 422

