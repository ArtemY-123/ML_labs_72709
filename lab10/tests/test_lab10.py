import json
import os
from hashlib import sha256

import numpy as np
import pytest
from fastapi.testclient import TestClient

from lab10.src.data import DATA_DIR, fixed_test_set
from lab10.src.model import preprocess
from lab10.src.monitoring import DriftMonitor, JsonlLog
from lab10.src.service import create_app


@pytest.fixture
def api(tmp_path):
    app = create_app(log_dir=tmp_path)
    with TestClient(app) as client:
        yield client, app, tmp_path


def test_preprocess_preserves_normalized_pixels():
    pixels = np.linspace(0, 1, num=784).reshape(28, 28)
    image = preprocess(pixels.tolist())

    assert image.shape == (1, 1, 28, 28)
    assert image.dtype == np.float32
    np.testing.assert_array_equal(image[0, 0], pixels.astype(np.float32))


@pytest.mark.parametrize("value", [-0.01, 1.01, float("nan"), float("inf")])
def test_preprocess_rejects_bad_range(value):
    with pytest.raises(ValueError, match="between 0 and 1"):
        preprocess(np.full((28, 28), value))


def test_preprocess_rejects_wrong_shape():
    with pytest.raises(ValueError, match="28 rows of 28 pixels"):
        preprocess(np.zeros((1, 28, 28)))


def test_health_and_prediction_log(api):
    client, app, log_dir = api
    loaded_model = app.state.model
    assert client.get("/health").json() == {"status": "ok", "model": "baseline.onnx"}

    pixels = [[0] * 28 for _ in range(28)]
    response = client.post("/predict", json={"pixels": pixels})
    assert response.status_code == 200
    result = response.json()
    probabilities = result["probabilities"]
    assert len(probabilities) == 10
    assert all(0 <= score <= 1 for score in probabilities)
    assert sum(probabilities) == pytest.approx(1.0, abs=1e-6)
    assert result["prediction"] == int(np.argmax(probabilities))
    assert result["confidence"] == max(probabilities)
    assert app.state.model is loaded_model

    health, prediction = map(json.loads, (log_dir / "requests.jsonl").read_text().splitlines())
    assert (health["path"], health["status"], health["input_hash"]) == ("/health", 200, None)
    assert prediction["input_hash"] == sha256(preprocess(pixels).astype("<f4").tobytes()).hexdigest()
    assert prediction["prediction"] == result["prediction"]
    assert prediction["confidence"] == result["confidence"]
    assert prediction["latency_ms"] >= 0


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"pixels": [[0] * 28] * 27},
        {"pixels": [[0] * 27] * 28},
        {"pixels": [[2] * 28] * 28},
        {"pixels": [["0.5"] * 28] * 28},
        {"pixels": [[True] * 28] * 28},
    ],
)
def test_invalid_payload_returns_400(api, payload):
    client, _, log_dir = api
    response = client.post("/predict", json=payload)

    assert response.status_code == 400
    assert response.json()["detail"][0]["message"]
    record = json.loads((log_dir / "requests.jsonl").read_text())
    assert record["status"] == 400
    assert record["prediction"] is None


def test_malformed_json_returns_400(api):
    client, _, _ = api
    response = client.post("/predict", content='{"pixels":', headers={"Content-Type": "application/json"})
    assert response.status_code == 400
    assert response.json()["detail"]


def test_drift_alert_requires_a_complete_window(tmp_path):
    reference = np.linspace(0, 0.4, 200)
    monitor = DriftMonitor(reference, JsonlLog(tmp_path), window_size=200)
    for value in reference:
        monitor.observe(value)
    for _ in range(199):
        monitor.observe(0.9)
    log = tmp_path / "drift.jsonl"
    assert len(log.read_text().splitlines()) == 1
    monitor.observe(0.9)

    stable, shifted = map(json.loads, log.read_text().splitlines())
    assert stable["event"] == "drift_check"
    assert shifted["event"] == "drift_alert"
    assert stable["p_value"] >= 0.01 > shifted["p_value"]


def test_accuracy_regression(api):
    _, app, _ = api
    images, labels = fixed_test_set(os.environ.get("LAB10_DATA_DIR", DATA_DIR))
    assert len(labels) == 1000
    batch = np.stack([preprocess(pixels)[0] for pixels in images])
    predictions = np.concatenate([
        app.state.model.probabilities(batch[start:start + 64]).argmax(axis=1)
        for start in range(0, len(batch), 64)
    ])
    accuracy = float(np.mean(predictions == labels))
    lab08_accuracy = 0.9077
    threshold = 1.0 if os.environ.get("LAB10_DEMO_FAIL_ACCURACY") == "true" else lab08_accuracy - 0.02
    print(f"Accuracy on 1000 fixed test images: {accuracy:.2%} (minimum {threshold:.2%})")
    assert accuracy >= threshold, f"Accuracy {accuracy:.2%} fell below the {threshold:.2%} gate."
