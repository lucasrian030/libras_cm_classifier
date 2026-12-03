"""Testes do Modulo 3 (ESI): servico FastAPI de inferencia."""

import pandas as pd
from fastapi.testclient import TestClient

from src.data_pipeline.preprocess import LANDMARK_COLS
from src.service.app import app
from src.utils.config import PROJECT_ROOT


def test_health_and_model_info() -> None:
    with TestClient(app) as client:
        resp_health = client.get("/health")
        assert resp_health.status_code == 200
        body = resp_health.json()
        assert body["status"] == "ok"
        assert body["model_loaded"] is True

        resp_info = client.get("/model-info")
        assert resp_info.status_code == 200
        info = resp_info.json()
        assert info["architecture"] == "HandshapeMLP"
        assert info["num_classes"] == 12


def test_predict_real_test_sample() -> None:
    test_path = PROJECT_ROOT / "data" / "processed" / "test.parquet"
    df_test = pd.read_parquet(test_path)
    sample_row = df_test.iloc[0]
    coords = sample_row[LANDMARK_COLS].astype(float).tolist()

    with TestClient(app) as client:
        resp = client.post(
            "/predict",
            json={
                "landmarks": coords,
                "already_normalized": True,
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["predicted_class"] in set(df_test["label"].unique())
        assert 0.0 <= data["confidence"] <= 1.0
        assert len(data["probabilities"]) == 12


def test_web_demo_and_metadata_served() -> None:
    with TestClient(app) as client:
        resp_root = client.get("/")
        assert resp_root.status_code == 200
        assert "text/html" in resp_root.headers["content-type"]

        resp_cls = client.get("/assets/classes.json")
        assert resp_cls.status_code == 200
        assert len(resp_cls.json()) == 12


def test_predict_rejects_wrong_landmark_length() -> None:
    with TestClient(app) as client:
        resp = client.post("/predict", json={"landmarks": [0.0, 1.0, 2.0]})
        assert resp.status_code == 422
