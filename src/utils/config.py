"""Carregamento centralizado de configuracoes e caminhos do projeto."""

from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PARAMS_PATH = PROJECT_ROOT / "configs" / "params.yaml"


def load_params(params_path: Path | str = DEFAULT_PARAMS_PATH) -> dict[str, Any]:
    """Carrega o arquivo YAML de parametros do projeto."""
    path = Path(params_path)
    with path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)
