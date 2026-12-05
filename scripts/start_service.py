"""Entrypoint de producao (Hugging Face Spaces / Docker).

Garante que os binarios do modelo campeao estejam presentes em models/artifacts/
(baixando via DVC do DagsHub usando DAGSHUB_USER e DAGSHUB_TOKEN caso necessario)
e inicia o servidor Uvicorn na porta configurada (padrao 7860 para HF Spaces).
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = [
    "models/artifacts/mlp_model.pt",
    "models/artifacts/preprocessor.joblib",
    "models/artifacts/label_encoder.joblib",
]


def ensure_model_artifacts() -> None:
    missing = [p for p in ARTIFACTS if not (PROJECT_ROOT / p).exists()]
    if not missing:
        print("Artefatos do modelo ja presentes localmente.")
        return

    print(f"Artefatos ausentes: {missing}. Baixando via DVC do DagsHub...")
    user = os.getenv("DAGSHUB_USER", "").strip()
    token = os.getenv("DAGSHUB_TOKEN", "").strip()

    if user and token:
        subprocess.run(
            ["dvc", "remote", "modify", "origin", "--local", "auth", "basic"],
            cwd=PROJECT_ROOT,
            check=True,
        )
        subprocess.run(
            ["dvc", "remote", "modify", "origin", "--local", "user", user],
            cwd=PROJECT_ROOT,
            check=True,
        )
        subprocess.run(
            ["dvc", "remote", "modify", "origin", "--local", "password", token],
            cwd=PROJECT_ROOT,
            check=True,
        )
    else:
        print(
            "AVISO: DAGSHUB_USER / DAGSHUB_TOKEN nao definidos. "
            "Tentando dvc pull sem autenticacao (funciona se o repo DagsHub for publico)."
        )

    subprocess.run(["dvc", "pull", *ARTIFACTS], cwd=PROJECT_ROOT, check=True)
    print("Artefatos baixados com sucesso via DVC!")


def main() -> None:
    ensure_model_artifacts()
    port = os.getenv("PORT", "7860")
    cmd = [
        sys.executable,
        "-m",
        "uvicorn",
        "src.service.app:app",
        "--host",
        "0.0.0.0",
        "--port",
        port,
    ]
    os.execvp(cmd[0], cmd)


if __name__ == "__main__":
    main()
