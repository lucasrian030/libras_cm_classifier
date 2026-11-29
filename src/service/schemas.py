"""Contratos Pydantic de entrada e saida da API de classificacao em Libras."""

from pydantic import BaseModel, Field


class LandmarkPredictionRequest(BaseModel):
    """Vetor de 63 coordenadas (21 landmarks x 3 eixos: x, y, z)."""

    landmarks: list[float] = Field(
        ...,
        min_length=63,
        max_length=63,
        description="Lista com 63 floats representando os 21 landmarks 3D da mao (x0,y0,z0,...,x20,y20,z20).",
    )
    hand_side: str | None = Field(
        default="Right",
        description="Lateralidade detectada pelo MediaPipe ('Left' ou 'Right').",
    )
    aspect_ratio: float | None = Field(
        default=1.3333,
        gt=0,
        description="Proporcao largura/altura do frame da camera (ex.: 1.3333 para 4:3).",
    )
    already_normalized: bool = Field(
        default=False,
        description="Marque True apenas se os landmarks ja estiverem normalizados geometricamente.",
    )


class LandmarkPredictionResponse(BaseModel):
    """Resultado da classificacao de configuracao de mao em Libras."""

    predicted_class: str
    confidence: float
    probabilities: dict[str, float]
