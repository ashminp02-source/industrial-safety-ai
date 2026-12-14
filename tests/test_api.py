# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 ashminp02
import importlib

import pytest

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    import safetyai.api as api
    import safetyai.config as config
    from safetyai.maintenance.data import simulate_ai4i
    from safetyai.maintenance.train import train

    tmp = tmp_path_factory.mktemp("home")
    model_path = tmp / "maintenance.joblib"
    train(simulate_ai4i(3000, seed=5), "simulated", out_path=model_path, reports_dir=tmp)
    config.MAINTENANCE_MODEL_PATH = model_path
    config.PPE_WEIGHTS_PATH = tmp / "missing.pt"
    api = importlib.reload(api)
    api.INCIDENT_DB = tmp / "incidents.db"
    return TestClient(api.app)


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["maintenance_model"] and not body["ppe_model"]


def test_predict(client):
    r = client.post("/maintenance/predict", json={
        "type": "L", "air_temp_k": 300, "process_temp_k": 308.5, "rpm": 1250,
        "torque_nm": 70, "tool_wear_min": 230})
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["failure_probability"] <= 1
    assert body["alert_level"] in {"OK", "WARNING", "CRITICAL"}


def test_predict_validates_input(client):
    r = client.post("/maintenance/predict", json={
        "type": "Z", "air_temp_k": 300, "process_temp_k": 310, "rpm": 1500,
        "torque_nm": 40, "tool_wear_min": 10})
    assert r.status_code == 422


def test_ppe_without_weights_returns_503(client):
    r = client.post("/ppe/check", files={"file": ("x.png", b"not-an-image", "image/png")})
    assert r.status_code in {400, 503}


def test_predict_batch_csv(client):
    from safetyai.maintenance.data import simulate_ai4i

    csv = simulate_ai4i(50, seed=9).to_csv(index=False).encode()
    r = client.post("/maintenance/predict-batch", files={"file": ("s.csv", csv, "text/csv")})
    assert r.status_code == 200
    assert r.json()["rows"] == 50


def test_predict_batch_bad_csv(client):
    bad = {"file": ("s.csv", b"a,b\n1,2", "text/csv")}
    r = client.post("/maintenance/predict-batch", files=bad)
    assert r.status_code == 400


def test_incidents_endpoints(client):
    assert client.get("/incidents").json() == []
    assert client.get("/incidents/summary").json()["total"] == 0
