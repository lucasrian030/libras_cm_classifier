"""Data Augmentation puramente geometrico no espaco 3D de landmarks.

Alinhado a metodologia do main.tex: aplicado EXCLUSIVAMENTE no conjunto de treino
(nunca em validacao ou teste), simulando pequenas rotacoes de punho em [-15, 15] graus,
cisalhamento (shear) leve e microvariacoes articulares (ruido gaussiano suave).
"""

from __future__ import annotations

import numpy as np

from src.data_pipeline.preprocess import NUM_LANDMARKS


def _rotation_matrix_xyz(ax: float, ay: float, az: float) -> np.ndarray:
    cx, sx = np.cos(ax), np.sin(ax)
    cy, sy = np.cos(ay), np.sin(ay)
    cz, sz = np.cos(az), np.sin(az)

    rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
    ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rz @ ry @ rx


def augment_landmarks(
    x: np.ndarray,
    y: np.ndarray,
    copies_per_sample: int = 2,
    max_rotation_deg: float = 15.0,
    max_shear: float = 0.08,
    noise_std: float = 0.012,
    random_seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Gera copias aumentadas geometricamente dos landmarks (N, 63) ja normalizados."""
    if copies_per_sample <= 0:
        return x, y

    rng = np.random.default_rng(random_seed)
    n_samples = len(x)
    x_list = [x.astype(np.float32)]
    y_list = [y]

    max_rad = np.deg2rad(max_rotation_deg)

    for _ in range(copies_per_sample):
        aug_batch = np.empty_like(x, dtype=np.float32)
        for i in range(n_samples):
            pts = x[i].reshape(NUM_LANDMARKS, 3).astype(np.float64)

            # Rotacao 3D suave (maior em Z no plano da camera, menor em X/Y para preservar z)
            az = rng.uniform(-max_rad, max_rad)
            ax = rng.uniform(-max_rad * 0.5, max_rad * 0.5)
            ay = rng.uniform(-max_rad * 0.5, max_rad * 0.5)
            rot = _rotation_matrix_xyz(ax, ay, az)
            pts = pts @ rot.T

            # Cisalhamento (shear) suave no plano XY
            sh_xy = rng.uniform(-max_shear, max_shear)
            sh_yx = rng.uniform(-max_shear, max_shear)
            shear = np.array([[1.0, sh_xy, 0.0], [sh_yx, 1.0, 0.0], [0.0, 0.0, 1.0]])
            pts = pts @ shear.T

            # Microvariacao articular (ruido gaussiano leve), mantendo o pulso (0) na origem
            noise = rng.normal(0.0, noise_std, size=pts.shape)
            noise[0] = 0.0
            pts = pts + noise

            # Renormaliza pelo segmento pulso (0) -> marco 9 para manter invariancia de escala
            scale = float(np.linalg.norm(pts[9] - pts[0]))
            if scale > 1e-6:
                pts = (pts - pts[0]) / scale

            aug_batch[i] = pts.reshape(-1).astype(np.float32)

        x_list.append(aug_batch)
        y_list.append(y)

    return np.vstack(x_list), np.concatenate(y_list)
