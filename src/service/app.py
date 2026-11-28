"""API REST (FastAPI) que encapsula o binario do modelo MLP treinado."""

from fastapi import FastAPI

app = FastAPI(
    title="Libras Handshape Classifier API",
    description="Servico de inferencia para classificacao de configuracoes de maos em Libras via landmarks e MLP.",
    version="0.1.0",
)


@app.get("/health")
def health_check() -> dict[str, str]:
    """Verifica se o servico esta ativo."""
    return {"status": "ok"}
