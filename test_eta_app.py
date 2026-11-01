import pytest
from fastapi.testclient import TestClient
from eta_app import app, model

client = TestClient(app)

VALID_INSTANCE = {
    "distance_km": 10.5,
    "n_stops": 3,
    "hour": 14,
    "weekday": 2,
    "traffic_index": 0.4,
    "rain": 0,
    "weight_kg": 15.0
}

def test_valid_request():
    response = client.post("/v1/models/eta:predict", json={"instances": [VALID_INSTANCE]})
    assert response.status_code == 200
    data = response.json()
    assert "predictions" in data
    assert len(data["predictions"]) == 1
    assert isinstance(data["predictions"][0], float)
    assert "model_version" in data
    assert "request_id" in data
    assert "X-Request-ID" in response.headers

def test_batch_order_preserved():
    instances = [
        {**VALID_INSTANCE, "distance_km": 5.0},
        {**VALID_INSTANCE, "distance_km": 50.0},
        {**VALID_INSTANCE, "distance_km": 100.0}
    ]
    response = client.post("/v1/models/eta:predict", json={"instances": instances})
    assert response.status_code == 200
    data = response.json()
    assert len(data["predictions"]) == 3

def test_invalid_input_negative_distance():
    invalid = {**VALID_INSTANCE, "distance_km": 0.0}
    response = client.post("/v1/models/eta:predict", json={"instances": [invalid]})
    assert response.status_code == 422
    data = response.json()
    assert data["error"] == "validation_failed"
    assert any(d["field"] == "instances.0.distance_km" for d in data["details"])

def test_invalid_input_invalid_rain():
    invalid = {**VALID_INSTANCE, "rain": 2}
    response = client.post("/v1/models/eta:predict", json={"instances": [invalid]})
    assert response.status_code == 422
    data = response.json()
    assert data["error"] == "validation_failed"
    assert any(d["field"] == "instances.0.rain" for d in data["details"])

def test_invalid_input_weight_out_of_bounds():
    invalid = {**VALID_INSTANCE, "weight_kg": 1500.0}
    response = client.post("/v1/models/eta:predict", json={"instances": [invalid]})
    assert response.status_code == 422
    data = response.json()
    assert data["error"] == "validation_failed"
    assert any(d["field"] == "instances.0.weight_kg" for d in data["details"])

def test_cross_field_rule_infeasible():
    invalid = {**VALID_INSTANCE, "distance_km": 200.0, "n_stops": 25}
    response = client.post("/v1/models/eta:predict", json={"instances": [invalid]})
    assert response.status_code == 422
    data = response.json()
    assert data["error"] == "validation_failed"
    assert any("infeasible" in d["msg"].lower() for d in data["details"])

def test_batch_size_limits():
    response_empty = client.post("/v1/models/eta:predict", json={"instances": []})
    assert response_empty.status_code == 422

    too_large = [VALID_INSTANCE] * 501
    response_large = client.post("/v1/models/eta:predict", json={"instances": too_large})
    assert response_large.status_code == 422

def test_request_id_echo_and_generation():
    custom_id = "my-custom-request-id-999"
    
    response_custom = client.post(
        "/v1/models/eta:predict",
        json={"instances": [VALID_INSTANCE]},
        headers={"X-Request-ID": custom_id}
    )
    assert response_custom.status_code == 200
    assert response_custom.headers["X-Request-ID"] == custom_id
    assert response_custom.json()["request_id"] == custom_id

    response_generated = client.post(
        "/v1/models/eta:predict",
        json={"instances": [VALID_INSTANCE]}
    )
    assert response_generated.status_code == 200
    assert "X-Request-ID" in response_generated.headers
    assert response_generated.json()["request_id"] == response_generated.headers["X-Request-ID"]

def test_request_id_in_error():
    custom_id = "error-tracking-id-456"
    invalid = {**VALID_INSTANCE, "distance_km": -5.0}
    response = client.post(
        "/v1/models/eta:predict",
        json={"instances": [invalid]},
        headers={"X-Request-ID": custom_id}
    )
    assert response.status_code == 422
    assert response.headers["X-Request-ID"] == custom_id
    assert response.json()["request_id"] == custom_id

def test_metrics_endpoint():
    client.post("/v1/models/eta:predict", json={"instances": [VALID_INSTANCE]})
    
    response = client.get("/metrics")
    assert response.status_code == 200
    body = response.text
    assert "eta_requests_total" in body
    assert "eta_request_latency_seconds" in body

def test_generic_500_monkeypatch(monkeypatch):
    def mock_predict(df):
        raise RuntimeError("Database connection lost or model corruption")

    monkeypatch.setattr(model, "predict", mock_predict)

    response = client.post("/v1/models/eta:predict", json={"instances": [VALID_INSTANCE]})
    assert response.status_code == 500
    data = response.json()
    assert data["error"] == "internal_error"
    assert "Database connection lost" not in str(data)
    assert "request_id" in data
    assert "X-Request-ID" in response.headers