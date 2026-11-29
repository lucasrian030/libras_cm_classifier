"""Testes do pipeline de dados e carregamento de configuracao."""

import numpy as np

from src.data_pipeline.collect import flatten_sample
from src.data_pipeline.preprocess import normalize_landmarks_array
from src.utils.config import load_params


def test_load_params_has_required_sections() -> None:
    params = load_params()
    for section in ("project", "data", "preprocessing", "split", "model", "service"):
        assert section in params


def test_flatten_sample_valid_21_landmarks() -> None:
    sample = {
        "id": 1,
        "created_at": "2026-11-27T21:00:00Z",
        "person_id": "P_abc12345",
        "session_id": "S_11223344",
        "label": "CM_01",
        "hand_side": "Right",
        "detection_confidence": 0.95,
        "aspect_ratio": 1.3333,
        "device_type": "desktop",
        "landmarks": [{"x": i * 0.01, "y": i * 0.02, "z": -i * 0.005} for i in range(21)],
    }
    flat = flatten_sample(sample)
    assert flat is not None
    assert flat["person_id"] == "P_abc12345"
    assert flat["label"] == "CM_01"
    assert flat["aspect_ratio"] == 1.3333
    assert flat["x0"] == 0.0
    assert flat["z20"] == -0.1


def test_flatten_sample_rejects_invalid_landmark_count() -> None:
    invalid = {"person_id": "P_1", "label": "CM_01", "landmarks": [{"x": 0, "y": 0, "z": 0}]}
    assert flatten_sample(invalid) is None


def test_geometric_normalization_wrist_origin_and_unit_scale() -> None:
    pts = np.zeros((21, 3), dtype=np.float64)
    pts[0] = [0.5, 0.8, 0.0]
    pts[9] = [0.5, 0.6, 0.0]
    pts[4] = [0.6, 0.7, 0.0]

    norm_right, scale, z_ratio = normalize_landmarks_array(
        pts, aspect_ratio=1.3333, hand_side="Right"
    )
    assert np.allclose(norm_right[0], [0.0, 0.0, 0.0])
    assert np.isclose(np.linalg.norm(norm_right[9] - norm_right[0]), 1.0)
    assert np.isclose(scale, 0.2)
    assert np.isclose(z_ratio, 0.0)

    norm_left, _, _ = normalize_landmarks_array(pts, aspect_ratio=1.3333, hand_side="Left")
    assert np.isclose(norm_left[4, 0], -norm_right[4, 0])
    assert np.isclose(norm_left[4, 1], norm_right[4, 1])
