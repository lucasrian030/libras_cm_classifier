"""Contratos Pydantic de entrada e saida da API de classificacao em Libras."""

from pydantic import BaseModel, Field


class LandmarkPredictionRequest(BaseModel):
    """Vetor de 63 coordenadas (21 landmarks x 3 eixos: x, y, z)."""

    landmarks: list[float] = Field(
        ...,
        min_length=63,
        max_length=63,
        description="Lista com 63 floats representando os 21 landmarks 3D da mao.",
    )


class LandmarkPredictionResponse(BaseModel):
    """Resultado da classificacao de configuracao de mao em Libras."""

    predicted_class: str
    confidence: float
    probabilities: dict[str, float]
