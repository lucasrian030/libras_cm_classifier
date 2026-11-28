"""Testes do pipeline de dados e carregamento de configuracao."""

from src.utils.config import load_params


def test_load_params_has_required_sections() -> None:
    params = load_params()
    for section in ("project", "data", "preprocessing", "split", "model", "service"):
        assert section in params
