"""
tests/test_api.py

Automated FastAPI smoke & contract verification suite for Space Weather AI Mission Control.
"""

from fastapi.testclient import TestClient
import pytest

from api import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_health_endpoint_verifies_sha256_artifacts(client: TestClient):
    resp = client.get("/api/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["sha256_verified"] is True
    assert body["verified_artifacts_count"] == 14


def test_benchmarks_endpoint_returns_all_four_horizons(client: TestClient):
    resp = client.get("/api/benchmarks")
    assert resp.status_code == 200
    body = resp.json()
    assert body["horizons"] == ["t+1h", "t+3h", "t+6h", "t+12h"]
    for h in ["t+1h", "t+3h", "t+6h", "t+12h"]:
        assert h in body["per_horizon_metrics"]
        assert "Stacking Ensemble" in body["per_horizon_metrics"][h]


def test_predict_may_2024_g5_superstorm_disturbed_regime(client: TestClient):
    payload = {
        "velocity": 719.1,
        "proton_density": 24.0,
        "imf_bz": -25.2,
        "imf_bx": -7.3,
        "imf_by": -14.1,
        "temperature": 439243.0,
        "current_dst": -406.0,
        "engine": "ensemble",
    }
    resp = client.post("/api/predict", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert body["conformal_regime"] == "disturbed"
    assert body["forecasts"][0]["horizon"] == "t+1h"
    assert body["forecasts"][0]["predicted_dst"] < -300.0


def test_predict_rejects_out_of_bounds_telemetry(client: TestClient):
    payload = {
        "velocity": 9999.0,
        "proton_density": 10.0,
        "imf_bz": -5.0,
    }
    resp = client.post("/api/predict", json=payload)
    assert resp.status_code == 422


def test_report_pdf_returns_valid_pdf_stream(client: TestClient):
    payload = {
        "velocity": 719.1,
        "proton_density": 24.0,
        "imf_bz": -25.2,
        "imf_bx": -7.3,
        "imf_by": -14.1,
        "temperature": 439243.0,
        "current_dst": -406.0,
        "engine": "ensemble",
    }
    resp = client.post("/api/report/pdf", json=payload)
    assert resp.status_code == 200
    assert "application/pdf" in resp.headers.get("content-type", "")
    assert len(resp.content) > 10_000
    assert resp.content.startswith(b"%PDF")
