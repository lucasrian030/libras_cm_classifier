"""Experimentos e tuning de hiperparametros da MLP com validacao cruzada LOSO.

Alinhado a metodologia do main.tex:
- Validacao Leave-One-Subject-Out (LeaveOneGroupOut sobre person_id) em train_val.parquet.
- PCA opcional (R^2 in {None, 0.99, 0.95}) ajustado ESTRITAMENTE dentro de cada fold de treino.
- Data Augmentation geometrico 3D aplicado ESTRITAMENTE no fold de treino.
- Otimizacao pela metrica F1-Score (Macro), reportando media e desvio padrao entre voluntarios.
- Suporta execucao tanto local (CPU) quanto no Google Colab (GPU CUDA automatica).

Uso:
    poetry run python -m src.model_pipeline.experiments
    poetry run python -m src.model_pipeline.experiments --max-trials 12
"""

from __future__ import annotations

import argparse
import json
import time
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.preprocessing import LabelEncoder

from src.data_pipeline.preprocess import LANDMARK_COLS
from src.model_pipeline.augmentation import augment_landmarks
from src.model_pipeline.mlp import get_device, predict_proba, train_mlp_model
from src.utils.config import PROJECT_ROOT, load_params


def build_search_space(params: dict[str, Any]) -> list[dict[str, Any]]:
    """Constroi a grade de configuracoes candidatas da MLP a partir de params.yaml."""
    exp_cfg = params.get("experiments", {})
    hidden_grid = exp_cfg.get("hidden_layers_grid", [[128, 64], [256, 128], [128, 64, 32]])
    dropout_grid = exp_cfg.get("dropout_grid", [0.15, 0.3])
    lr_grid = exp_cfg.get("learning_rate_grid", [1e-3, 5e-4])
    pca_grid = exp_cfg.get("pca_variance_grid", [None, 0.99, 0.95])
    aug_grid = exp_cfg.get("augmentation_copies_grid", [0, 2])

    candidates: list[dict[str, Any]] = []
    for hidden, dropout, lr, pca_var, aug_copies in product(
        hidden_grid, dropout_grid, lr_grid, pca_grid, aug_grid
    ):
        candidates.append(
            {
                "hidden_layers": list(hidden),
                "dropout": float(dropout),
                "learning_rate": float(lr),
                "pca_variance": None if pca_var is None else float(pca_var),
                "augmentation_copies": int(aug_copies),
                "activation": exp_cfg.get("activation", "relu"),
                "weight_decay": float(exp_cfg.get("weight_decay", 1e-4)),
                "batch_size": int(exp_cfg.get("batch_size", 32)),
                "epochs": int(exp_cfg.get("epochs", 80)),
                "patience": int(exp_cfg.get("patience", 10)),
            }
        )
    return candidates


def evaluate_candidate_loso(
    x_all: np.ndarray,
    y_all: np.ndarray,
    groups: np.ndarray,
    num_classes: int,
    cfg: dict[str, Any],
    seed: int = 42,
) -> dict[str, Any]:
    """Avalia uma configuracao candidata de MLP usando Leave-One-Subject-Out (LOSO)."""
    logo = LeaveOneGroupOut()
    device = get_device()
    fold_f1s: list[float] = []
    fold_accs: list[float] = []
    pca_dims: list[int] = []
    start_t = time.perf_counter()

    for fold_idx, (tr_idx, va_idx) in enumerate(logo.split(x_all, y_all, groups)):
        x_tr, y_tr = x_all[tr_idx], y_all[tr_idx]
        x_va, y_va = x_all[va_idx], y_all[va_idx]

        if cfg["augmentation_copies"] > 0:
            x_tr, y_tr = augment_landmarks(
                x_tr,
                y_tr,
                copies_per_sample=cfg["augmentation_copies"],
                random_seed=seed + fold_idx,
            )

        if cfg["pca_variance"] is not None:
            pca = PCA(n_components=cfg["pca_variance"], svd_solver="full", random_state=seed)
            x_tr = pca.fit_transform(x_tr)
            x_va = pca.transform(x_va)
            pca_dims.append(int(pca.n_components_))
        else:
            pca_dims.append(int(x_tr.shape[1]))

        model, _ = train_mlp_model(
            x_tr,
            y_tr,
            x_va,
            y_va,
            num_classes=num_classes,
            hidden_layers=cfg["hidden_layers"],
            dropout=cfg["dropout"],
            activation=cfg["activation"],
            learning_rate=cfg["learning_rate"],
            weight_decay=cfg["weight_decay"],
            batch_size=cfg["batch_size"],
            epochs=cfg["epochs"],
            patience=cfg["patience"],
            seed=seed + fold_idx,
            device=device,
        )

        probs = predict_proba(model, x_va, device=device)
        preds = probs.argmax(axis=1)
        fold_f1s.append(float(f1_score(y_va, preds, average="macro", zero_division=0)))
        fold_accs.append(float(accuracy_score(y_va, preds)))

    elapsed = time.perf_counter() - start_t
    return {
        "hidden_layers": json.dumps(cfg["hidden_layers"]),
        "dropout": cfg["dropout"],
        "learning_rate": cfg["learning_rate"],
        "pca_variance": cfg["pca_variance"] if cfg["pca_variance"] is not None else 1.0,
        "avg_input_dim": round(float(np.mean(pca_dims)), 1),
        "augmentation_copies": cfg["augmentation_copies"],
        "loso_f1_macro_mean": round(float(np.mean(fold_f1s)), 4),
        "loso_f1_macro_std": round(float(np.std(fold_f1s)), 4),
        "loso_accuracy_mean": round(float(np.mean(fold_accs)), 4),
        "loso_accuracy_std": round(float(np.std(fold_accs)), 4),
        "n_folds": len(fold_f1s),
        "elapsed_sec": round(elapsed, 2),
        "_raw_config": cfg,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Tuning LOSO de hiperparametros para MLP.")
    parser.add_argument(
        "--max-trials",
        type=int,
        default=24,
        help="Numero maximo de combinacoes avaliadas (amostragem aleatoria se grade for maior).",
    )
    args = parser.parse_args()

    params = load_params()
    seed = int(params["project"].get("random_seed", 42))
    processed_dir = PROJECT_ROOT / params["data"]["processed_dir"]
    metrics_dir = PROJECT_ROOT / params["evaluation"]["metrics_dir"]
    train_val_path = processed_dir / "train_val.parquet"

    if not train_val_path.exists():
        raise FileNotFoundError(
            f"Arquivo nao encontrado: {train_val_path}. "
            "Execute primeiro: poetry run python -m src.data_pipeline.split"
        )

    df = pd.read_parquet(train_val_path)
    x_all = df[LANDMARK_COLS].to_numpy(dtype=np.float32)
    groups = df[params["split"].get("group_column", "person_id")].astype(str).to_numpy()
    le = LabelEncoder()
    y_all = le.fit_transform(df[params["split"].get("label_column", "label")].astype(str))
    num_classes = len(le.classes_)

    candidates = build_search_space(params)
    if len(candidates) > args.max_trials:
        rng = np.random.default_rng(seed)
        chosen_idx = rng.choice(len(candidates), size=args.max_trials, replace=False)
        candidates = [candidates[i] for i in chosen_idx]

    print(
        f"Iniciando tuning LOSO em {get_device()} | {len(candidates)} configuracoes | "
        f"{len(np.unique(groups))} voluntarios (folds) | {num_classes} classes."
    )

    results: list[dict[str, Any]] = []
    for idx, cfg in enumerate(candidates, start=1):
        res = evaluate_candidate_loso(x_all, y_all, groups, num_classes, cfg, seed=seed)
        results.append(res)
        print(
            f"[{idx}/{len(candidates)}] hidden={cfg['hidden_layers']} drop={cfg['dropout']} "
            f"lr={cfg['learning_rate']} pca={cfg['pca_variance']} aug={cfg['augmentation_copies']} "
            f"-> F1={res['loso_f1_macro_mean']:.4f} +/- {res['loso_f1_macro_std']:.4f} "
            f"({res['elapsed_sec']}s)"
        )

    results_sorted = sorted(results, key=lambda r: r["loso_f1_macro_mean"], reverse=True)
    best = results_sorted[0]

    table_rows = [{k: v for k, v in r.items() if k != "_raw_config"} for r in results_sorted]
    results_df = pd.DataFrame(table_rows)

    metrics_dir.mkdir(parents=True, exist_ok=True)
    csv_path = metrics_dir / "experiments_loso.csv"
    best_path = metrics_dir / "best_hyperparams.json"

    results_df.to_csv(csv_path, index=False)
    best_payload = {
        "best_config": best["_raw_config"],
        "loso_f1_macro_mean": best["loso_f1_macro_mean"],
        "loso_f1_macro_std": best["loso_f1_macro_std"],
        "loso_accuracy_mean": best["loso_accuracy_mean"],
        "n_folds": best["n_folds"],
    }
    best_path.write_text(json.dumps(best_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\nTop 5 configuracoes (LOSO):")
    print(results_df.head(5).to_string(index=False))
    print(f"\nRanking salvo em: {csv_path}")
    print(f"Melhor configuracao salva em: {best_path}")


if __name__ == "__main__":
    main()
