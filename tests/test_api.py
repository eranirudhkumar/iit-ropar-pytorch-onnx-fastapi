
from pathlib import Path

import pytest

from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture
def client(monkeypatch):
    """
    Replace the real ONNX model with a fake model.

    This keeps API tests independent of ONNX Runtime.
    """

    class FakeONNXModel:

        model_path = Path("fake-model.onnx")

        def predict(self, features):
            return [1]

    monkeypatch.setattr(
        "app.main.ONNXModel",
        FakeONNXModel
    )

    # The context manager triggers FastAPI lifespan.
    with TestClient(app) as test_client:
        yield test_client


def test_liveness(client):

    response = client.get("/health/live")

    assert response.status_code == 200
    assert response.json() == {
        "status": "alive"
    }


def test_readiness(client):

    response = client.get("/health/ready")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ready",
        "model": "loaded"
    }


def test_prediction_success(client):

    response = client.post(
        "/predict",
        json={
            "features": [1.0, 2.0, 3.0, 4.0]
        }
    )

    assert response.status_code == 200

    assert response.json() == {
        "prediction": 1,
        "message": "Prediction successful"
    }


@pytest.mark.parametrize(
    "features",
    [
        [1.0, 2.0, 3.0],
        [1.0, 2.0, 3.0, 4.0, 5.0]
    ]
)
def test_invalid_feature_count(client, features):

    response = client.post(
        "/predict",
        json={
            "features": features
        }
    )

    assert response.status_code == 422


def test_extra_request_field_rejected(client):

    response = client.post(
        "/predict",
        json={
            "features": [1.0, 2.0, 3.0, 4.0],
            "unexpected": "value"
        }
    )

    assert response.status_code == 422


def test_model_not_ready(client):

    client.app.state.model = None

    response = client.get("/health/ready")

    assert response.status_code == 503


def test_prediction_when_model_not_ready(client):

    client.app.state.model = None

    response = client.post(
        "/predict",
        json={
            "features": [1.0, 2.0, 3.0, 4.0]
        }
    )

    assert response.status_code == 503


def test_prediction_internal_error(client):

    def failing_prediction(features):
        raise RuntimeError("Simulated inference failure")

    client.app.state.model.predict = failing_prediction

    response = client.post(
        "/predict",
        json={
            "features": [1.0, 2.0, 3.0, 4.0]
        }
    )

    assert response.status_code == 500

    assert response.json() == {
        "detail": "Internal prediction error"
    }
