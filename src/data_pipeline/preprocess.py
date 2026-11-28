"""Limpeza, validacao e normalizacao dos landmarks coletados.

Transforma os dados brutos de data/raw em data/interim/landmarks_clean.parquet:
- Remove amostras invalidas/duplicadas
- Normaliza coordenadas relativamente ao punho (landmark 0) e a escala da mao
"""


def main() -> None:
    raise NotImplementedError("Implementar pre-processamento dos landmarks.")


if __name__ == "__main__":
    main()
