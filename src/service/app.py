"""API REST (FastAPI) que encapsula o binario do modelo MLP treinado.

Execucao:
    poetry run uvicorn src.service.app:app --reload
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from src.data_pipeline.preprocess import normalize_landmarks_array
from src.model_pipeline.evaluate import load_trained_artifacts
from src.model_pipeline.mlp import predict_proba
from src.service.schemas import LandmarkPredictionRequest, LandmarkPredictionResponse
from src.utils.config import PROJECT_ROOT, load_params

_state: dict[str, Any] = {"model": None, "preprocessor": None, "label_encoder": None}


def load_service_artifacts(artifacts_dir: Path | None = None) -> None:
    """Carrega o modelo campeão e o pré-processador em memoria."""
    params = load_params()
    target_dir = artifacts_dir or (PROJECT_ROOT / params["model"]["artifacts_dir"])
    if not (target_dir / "mlp_model.pt").exists():
        _state.update({"model": None, "preprocessor": None, "label_encoder": None})
        return
    model, preprocessor, label_encoder = load_trained_artifacts(target_dir)
    _state.update({"model": model, "preprocessor": preprocessor, "label_encoder": label_encoder})


@asynccontextmanager
async def lifespan(_: FastAPI):
    load_service_artifacts()
    yield


app = FastAPI(
    title="Libras Handshape Classifier API",
    description=(
        "Servico de inferencia (Modulo 3 - ESI) para classificacao de configuracoes de maos "
        "em Libras via landmarks 3D e MLP."
    ),
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

STATIC_DIR = Path(__file__).resolve().parent / "static"
COLLECTOR_DIR = PROJECT_ROOT / "collector_app"

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
if (COLLECTOR_DIR / "images").exists():
    app.mount("/assets/images", StaticFiles(directory=COLLECTOR_DIR / "images"), name="cm-images")


@app.get("/", include_in_schema=False)
def serve_web_demo() -> FileResponse:
    """Serve a aplicacao web de demonstracao que consome POST /predict em tempo real."""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/assets/classes.json", include_in_schema=False)
def serve_classes_metadata() -> FileResponse:
    """Expoe os metadados (nome, descricao, imagem) das 12 CMs para a interface web."""
    return FileResponse(COLLECTOR_DIR / "classes.json")


@app.get("/health")
def health_check() -> dict[str, Any]:
    """Verifica se o servico esta ativo e se o binario do modelo esta carregado."""
    return {
        "status": "ok",
        "model_loaded": _state["model"] is not None,
    }


@app.get("/model-info")
def model_info() -> dict[str, Any]:
    """Retorna metadados da arquitetura MLP e classes suportadas."""
    if _state["model"] is None:
        raise HTTPException(
            status_code=503,
            detail="Modelo nao carregado. Execute o pipeline de treino (dvc repro) primeiro.",
        )
    model = _state["model"]
    le = _state["label_encoder"]
    pca = _state["preprocessor"].get("pca")
    return {
        "architecture": "HandshapeMLP",
        "input_dim": model.input_dim,
        "hidden_layers": model.hidden_layers,
        "dropout": model.dropout,
        "uses_pca": pca is not None,
        "num_classes": model.num_classes,
        "classes": le.classes_.tolist(),
    }


@app.post("/predict", response_model=LandmarkPredictionResponse)
def predict_handshape(payload: LandmarkPredictionRequest) -> LandmarkPredictionResponse:
    """Classifica uma configuracao de mao a partir de 21 landmarks 3D (63 floats)."""
    if _state["model"] is None:
        load_service_artifacts()
    if _state["model"] is None:
        raise HTTPException(
            status_code=503,
            detail="Binario do modelo nao encontrado em models/artifacts/mlp_model.pt.",
        )

    coords = np.asarray(payload.landmarks, dtype=np.float64)
    prep_bundle = _state["preprocessor"]
    prep_params = prep_bundle.get("preprocessing_params", {})

    if not payload.already_normalized:
        pts_norm, scale3d, _ = normalize_landmarks_array(
            coords,
            aspect_ratio=payload.aspect_ratio or float(prep_params.get("default_aspect_ratio", 4 / 3)),
            hand_side=payload.hand_side,
            correct_aspect_ratio=bool(prep_params.get("correct_aspect_ratio", True)),
            canonicalize_hand_side=bool(prep_params.get("canonicalize_hand_side", True)),
            normalize_relative_to_wrist=bool(prep_params.get("normalize_relative_to_wrist", True)),
            normalize_scale=bool(prep_params.get("normalize_scale", True)),
        )
        if scale3d <= 1e-6:
            raise HTTPException(
                status_code=422,
                detail="Landmarks degenerados: distancia entre pulso (0) e marco 9 e nula.",
            )
        features = pts_norm.reshape(1, -1).astype(np.float32)
    else:
        features = coords.reshape(1, -1).astype(np.float32)

    pca = prep_bundle.get("pca")
    if pca is not None:
        features = pca.transform(features).astype(np.float32)

    probs = predict_proba(_state["model"], features)[0]
    le = _state["label_encoder"]
    best_idx = int(np.argmax(probs))
    predicted_class = str(le.inverse_transform([best_idx])[0])
    confidence = float(probs[best_idx])

    prob_map = {
        str(cls_name): round(float(p), 4)
        for cls_name, p in zip(le.classes_.tolist(), probs.tolist())
    }

    return LandmarkPredictionResponse(
        predicted_class=predicted_class,
        confidence=round(confidence, 4),
        probabilities=prob_map,
    )
