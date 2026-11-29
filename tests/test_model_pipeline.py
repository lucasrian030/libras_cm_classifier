"""Testes de split sem vazamento, data augmentation 3D e treino basico da MLP."""

import numpy as np
import pandas as pd

from src.data_pipeline.preprocess import LANDMARK_COLS
from src.data_pipeline.split import split_by_person
from src.model_pipeline.augmentation import augment_landmarks
from src.model_pipeline.mlp import predict_proba, train_mlp_model


def test_split_by_person_has_zero_leakage() -> None:
    rows = []
    for pid in [f"P_{i}" for i in range(6)]:
        for lbl in ("CM_07", "CM_14", "CM_64"):
            for _ in range(5):
                rows.append({"person_id": pid, "label": lbl, **{c: 0.1 for c in LANDMARK_COLS}})
    df = pd.DataFrame(rows)

    train_val, train, val, test = split_by_person(df, val_size=0.2, test_size=0.2, random_seed=42)
    p_train = set(train["person_id"])
    p_val = set(val["person_id"])
    p_test = set(test["person_id"])

    assert p_train.isdisjoint(p_val)
    assert p_train.isdisjoint(p_test)
    assert p_val.isdisjoint(p_test)
    assert set(train_val["person_id"]) == (p_train | p_val)


def test_augment_landmarks_preserves_wrist_origin_and_scale() -> None:
    rng = np.random.default_rng(7)
    x = rng.normal(0.0, 0.5, size=(4, 63)).astype(np.float32)
    # Garante pulso na origem e marco 9 com norma 1
    for i in range(4):
        pts = x[i].reshape(21, 3)
        pts = pts - pts[0]
        pts[9] = [0.0, -1.0, 0.0]
        x[i] = pts.reshape(-1)
    y = np.array([0, 1, 0, 1])

    x_aug, y_aug = augment_landmarks(x, y, copies_per_sample=2, random_seed=7)
    assert x_aug.shape == (12, 63)
    assert y_aug.shape == (12,)

    for i in range(4, 12):
        pts = x_aug[i].reshape(21, 3)
        assert np.allclose(pts[0], [0.0, 0.0, 0.0], atol=1e-5)
        assert np.isclose(np.linalg.norm(pts[9] - pts[0]), 1.0, atol=1e-4)


def test_train_mlp_model_learns_separable_synthetic_data() -> None:
    rng = np.random.default_rng(0)
    x0 = rng.normal(-2.0, 0.2, size=(30, 12)).astype(np.float32)
    x1 = rng.normal(2.0, 0.2, size=(30, 12)).astype(np.float32)
    x_tr = np.vstack([x0[:20], x1[:20]])
    y_tr = np.array([0] * 20 + [1] * 20)
    x_va = np.vstack([x0[20:], x1[20:]])
    y_va = np.array([0] * 10 + [1] * 10)

    model, history = train_mlp_model(
        x_tr, y_tr, x_va, y_va, num_classes=2, hidden_layers=[32, 16], epochs=20, patience=10, seed=0
    )
    probs = predict_proba(model, x_va)
    assert probs.shape == (20, 2)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-4)
    assert history.best_val_f1 >= 0.9
