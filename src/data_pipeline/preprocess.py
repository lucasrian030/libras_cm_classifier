"""Limpeza, validacao e normalizacao geometrica dos landmarks coletados.

Transforma data/raw/landmarks_raw.parquet em data/interim/landmarks_clean.parquet:
1. Remove amostras com coordenadas ausentes, baixa confianca ou duplicadas.
2. Corrige proporcao de tela (aspect_ratio) para geometria isotropica entre PC e celular.
3. Canonicaliza mao esquerda para o referencial da mao direita (espelhando x -> -x).
4. Aplica normalizacao puramente geometrica (sem StandardScaler, conforme main.tex):
   - Translacao: pulso (marco 0) na origem (0, 0, 0).
   - Escala: divisao pela distancia euclidiana 3D entre o marco 0 e o marco 9.
5. Filtra amostras degeneradas (scale ~ 0) ou com inclinacao extrema no eixo z.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.utils.config import PROJECT_ROOT, load_params

NUM_LANDMARKS = 21
LANDMARK_COLS = [f"{axis}{i}" for i in range(NUM_LANDMARKS) for axis in ("x", "y", "z")]


def normalize_landmarks_array(
    coords: np.ndarray,
    aspect_ratio: float = 4 / 3,
    hand_side: str | None = None,
    correct_aspect_ratio: bool = True,
    canonicalize_hand_side: bool = True,
    normalize_relative_to_wrist: bool = True,
    normalize_scale: bool = True,
) -> tuple[np.ndarray, float, float]:
    """Normaliza geometricamente um vetor (21, 3) de landmarks.

    Retorna (coords_norm, scale3d, z_depth_ratio).
    """
    pts = np.asarray(coords, dtype=np.float64).reshape(NUM_LANDMARKS, 3).copy()

    # 1. Correcao de aspect ratio (no MediaPipe, x e z escalam com a largura da imagem)
    if correct_aspect_ratio and aspect_ratio and aspect_ratio > 0:
        pts[:, 0] *= aspect_ratio
        pts[:, 2] *= aspect_ratio

    # 2. Translacao: pulso (marco 0) na origem
    if normalize_relative_to_wrist:
        pts = pts - pts[0]

    # 3. Canonicalizacao de lateralidade: espelha mao esquerda no eixo x
    if canonicalize_hand_side and isinstance(hand_side, str) and hand_side.lower() == "left":
        pts[:, 0] *= -1.0

    # 4. Escala: distancia euclidiana 3D entre pulso (0) e base do dedo medio (9)
    vec_0_9 = pts[9] - pts[0]
    scale3d = float(np.linalg.norm(vec_0_9))
    z_depth_ratio = float(abs(vec_0_9[2]) / scale3d) if scale3d > 1e-8 else 1.0

    if normalize_scale and scale3d > 1e-8:
        pts = pts / scale3d

    return pts, scale3d, z_depth_ratio


def preprocess_dataframe(df: pd.DataFrame, params: dict) -> pd.DataFrame:
    """Executa limpeza, filtros de qualidade e normalizacao geometrica sobre o DataFrame bruto."""
    prep_cfg = params["preprocessing"]
    min_conf = float(prep_cfg.get("min_detection_confidence", 0.5))
    max_z_ratio = float(prep_cfg.get("max_z_depth_ratio", 0.65))
    default_ar = float(prep_cfg.get("default_aspect_ratio", 4 / 3))
    correct_ar = bool(prep_cfg.get("correct_aspect_ratio", True))
    canon_hand = bool(prep_cfg.get("canonicalize_hand_side", True))
    rel_wrist = bool(prep_cfg.get("normalize_relative_to_wrist", True))
    norm_scale = bool(prep_cfg.get("normalize_scale", True))
    drop_dups = bool(prep_cfg.get("drop_duplicates", True))

    initial_count = len(df)
    clean = df.dropna(subset=["person_id", "label", *LANDMARK_COLS]).copy()

    # Descarta pares (person_id, label) rejeitados na auditoria de qualidade (configs/params.yaml)
    exclude_pairs = prep_cfg.get("exclude_pairs") or []
    for pair in exclude_pairs:
        pid = pair.get("person_id")
        lbl = pair.get("label")
        if pid and lbl:
            clean = clean[~((clean["person_id"] == pid) & (clean["label"] == lbl))].copy()
        elif pid:
            clean = clean[clean["person_id"] != pid].copy()

    if "detection_confidence" in clean.columns:
        conf = pd.to_numeric(clean["detection_confidence"], errors="coerce")
        clean = clean[conf.isna() | (conf >= min_conf)].copy()

    if drop_dups:
        clean = clean.drop_duplicates(subset=["person_id", "label", *LANDMARK_COLS]).copy()

    normalized_rows: list[np.ndarray] = []
    valid_indices: list[int] = []
    scales: list[float] = []
    z_ratios: list[float] = []

    for idx, row in clean.iterrows():
        raw_ar = row.get("aspect_ratio")
        ar = float(raw_ar) if pd.notna(raw_ar) and float(raw_ar) > 0 else default_ar
        raw_pts = row[LANDMARK_COLS].to_numpy(dtype=np.float64)

        pts_norm, scale3d, z_ratio = normalize_landmarks_array(
            raw_pts,
            aspect_ratio=ar,
            hand_side=row.get("hand_side"),
            correct_aspect_ratio=correct_ar,
            canonicalize_hand_side=canon_hand,
            normalize_relative_to_wrist=rel_wrist,
            normalize_scale=norm_scale,
        )

        if scale3d <= 1e-6 or z_ratio > max_z_ratio:
            continue

        valid_indices.append(idx)
        normalized_rows.append(pts_norm.reshape(-1))
        scales.append(scale3d)
        z_ratios.append(z_ratio)

    result = clean.loc[valid_indices].copy().reset_index(drop=True)
    if normalized_rows:
        norm_matrix = np.vstack(normalized_rows)
        result[LANDMARK_COLS] = norm_matrix
    result["palm_scale_3d"] = scales
    result["z_depth_ratio"] = z_ratios

    discarded = initial_count - len(result)
    discard_pct = (discarded / initial_count * 100) if initial_count else 0.0
    print(
        f"Pre-processamento concluido: {len(result)}/{initial_count} amostras mantidas "
        f"(taxa de descarte: {discard_pct:.2f}%)."
    )
    return result


def main() -> None:
    params = load_params()
    raw_path = PROJECT_ROOT / params["data"]["raw_dir"] / "landmarks_raw.parquet"
    out_path = PROJECT_ROOT / params["data"]["interim_dir"] / "landmarks_clean.parquet"

    if not raw_path.exists():
        raise FileNotFoundError(
            f"Arquivo bruto nao encontrado em {raw_path}. "
            "Execute primeiro: poetry run python -m src.data_pipeline.collect --sync"
        )

    df_raw = pd.read_parquet(raw_path)
    df_clean = preprocess_dataframe(df_raw, params)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df_clean.to_parquet(out_path, index=False)
    print(f"Dataset limpo salvo em: {out_path}")


if __name__ == "__main__":
    main()
