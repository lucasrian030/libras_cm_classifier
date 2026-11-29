"""Divisao dos dados em treino, validacao e teste sem vazamento de voluntarios.

Garante que nenhum person_id apareca simultaneamente em mais de um conjunto:
- data/processed/test.parquet: voluntarios isolados exclusivamente para avaliacao final.
- data/processed/train_val.parquet: todos os voluntarios de desenvolvimento (usado no tuning LOSO).
- data/processed/train.parquet e data/processed/val.parquet: divisao agrupada por person_id
  usada no early stopping do treino final.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.utils.config import PROJECT_ROOT, load_params


def split_by_person(
    df: pd.DataFrame,
    group_col: str = "person_id",
    val_size: float = 0.15,
    test_size: float = 0.20,
    random_seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Separa voluntarios distintos em (train_val, train, val, test) sem vazamento."""
    persons = sorted(df[group_col].dropna().astype(str).unique().tolist())
    n_persons = len(persons)
    if n_persons < 3:
        raise ValueError(
            f"Sao necessarios pelo menos 3 voluntarios distintos ({group_col}) para separar "
            f"treino, validacao e teste sem vazamento. Encontrados: {n_persons}."
        )

    rng = np.random.default_rng(random_seed)
    shuffled = rng.permutation(persons).tolist()

    n_test = max(1, int(round(n_persons * test_size)))
    n_val = max(1, int(round(n_persons * val_size)))
    while n_test + n_val >= n_persons:
        if n_test > 1:
            n_test -= 1
        elif n_val > 1:
            n_val -= 1
        else:
            break

    test_persons = set(shuffled[:n_test])
    val_persons = set(shuffled[n_test : n_test + n_val])
    train_persons = set(shuffled[n_test + n_val :])

    assert test_persons.isdisjoint(val_persons)
    assert test_persons.isdisjoint(train_persons)
    assert val_persons.isdisjoint(train_persons)

    df_test = df[df[group_col].isin(test_persons)].reset_index(drop=True)
    df_val = df[df[group_col].isin(val_persons)].reset_index(drop=True)
    df_train = df[df[group_col].isin(train_persons)].reset_index(drop=True)
    df_train_val = df[df[group_col].isin(train_persons | val_persons)].reset_index(drop=True)

    return df_train_val, df_train, df_val, df_test


def main() -> None:
    params = load_params()
    split_cfg = params["split"]
    interim_path = PROJECT_ROOT / params["data"]["interim_dir"] / "landmarks_clean.parquet"
    processed_dir = PROJECT_ROOT / params["data"]["processed_dir"]
    metrics_dir = PROJECT_ROOT / params["evaluation"]["metrics_dir"]

    if not interim_path.exists():
        raise FileNotFoundError(
            f"Arquivo limpo nao encontrado em {interim_path}. "
            "Execute primeiro: poetry run python -m src.data_pipeline.preprocess"
        )

    df = pd.read_parquet(interim_path)
    df_train_val, df_train, df_val, df_test = split_by_person(
        df,
        group_col=split_cfg.get("group_column", "person_id"),
        val_size=float(split_cfg.get("val_size", 0.15)),
        test_size=float(split_cfg.get("test_size", 0.20)),
        random_seed=int(split_cfg.get("random_seed", 42)),
    )

    processed_dir.mkdir(parents=True, exist_ok=True)
    df_train_val.to_parquet(processed_dir / "train_val.parquet", index=False)
    df_train.to_parquet(processed_dir / "train.parquet", index=False)
    df_val.to_parquet(processed_dir / "val.parquet", index=False)
    df_test.to_parquet(processed_dir / "test.parquet", index=False)

    summary = {
        "train_persons": sorted(df_train["person_id"].unique().tolist()),
        "val_persons": sorted(df_val["person_id"].unique().tolist()),
        "test_persons": sorted(df_test["person_id"].unique().tolist()),
        "counts": {
            "train": int(len(df_train)),
            "val": int(len(df_val)),
            "train_val": int(len(df_train_val)),
            "test": int(len(df_test)),
        },
    }
    metrics_dir.mkdir(parents=True, exist_ok=True)
    (metrics_dir / "split_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("Split agrupado por person_id concluido sem vazamento:")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
