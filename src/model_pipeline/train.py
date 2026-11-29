"""Treinamento do modelo MLP campeao e exportacao dos artefatos binarios.

Carrega os hiperparametros de reports/metrics/best_hyperparams.json (se existir e
--use-best-tuned estiver ativo) ou de configs/params.yaml, treina a HandshapeMLP
com data augmentation geometrico 3D apenas no treino e PCA opcional, gera as curvas
de treinamento em reports/figures/training_curves.png e exporta os binarios em
models/artifacts/:
- mlp_model.pt (pesos + metadados da arquitetura)
- preprocessor.joblib (PCA opcional + parametros de normalizacao geometrica)
- label_encoder.joblib (codificador das 12 CMs)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import LabelEncoder

from src.data_pipeline.preprocess import LANDMARK_COLS
from src.model_pipeline.augmentation import augment_landmarks
from src.model_pipeline.mlp import TrainHistory, get_device, predict_proba, train_mlp_model
from src.utils.config import PROJECT_ROOT, load_params


def plot_training_curves(history: TrainHistory, output_path: Path) -> None:
    """Salva grafico de perda e F1 Macro (treino vs. validacao) por epoca."""
    epochs = list(range(1, len(history.train_loss) + 1))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    axes[0].plot(epochs, history.train_loss, label="Treino", linewidth=2)
    axes[0].plot(epochs, history.val_loss, label="Validação", linewidth=2)
    axes[0].axvline(history.best_epoch, color="gray", linestyle="--", alpha=0.7, label="Melhor época")
    axes[0].set_title("Curva de Perda (Cross-Entropy)")
    axes[0].set_xlabel("Época")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, alpha=0.25)
    axes[0].legend()

    axes[1].plot(epochs, history.train_f1, label="Treino", linewidth=2)
    axes[1].plot(epochs, history.val_f1, label="Validação", linewidth=2)
    axes[1].axvline(history.best_epoch, color="gray", linestyle="--", alpha=0.7, label="Melhor época")
    axes[1].set_title("Curva de F1-Score (Macro)")
    axes[1].set_xlabel("Época")
    axes[1].set_ylabel("F1 Macro")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].grid(True, alpha=0.25)
    axes[1].legend()

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def resolve_model_config(params: dict[str, Any], best_path: Path, use_best: bool) -> dict[str, Any]:
    """Combina configs/params.yaml com best_hyperparams.json (quando disponivel)."""
    model_cfg = dict(params["model"])
    if use_best and best_path.exists():
        tuned = json.loads(best_path.read_text(encoding="utf-8")).get("best_config", {})
        model_cfg.update(tuned)
        print(f"Usando hiperparametros otimizados de: {best_path}")
    return model_cfg


def main() -> None:
    parser = argparse.ArgumentParser(description="Treino do modelo MLP campeao.")
    parser.add_argument(
        "--no-best-tuned",
        action="store_true",
        help="Ignora best_hyperparams.json e usa somente configs/params.yaml.",
    )
    args = parser.parse_args()

    params = load_params()
    seed = int(params["project"].get("random_seed", 42))
    processed_dir = PROJECT_ROOT / params["data"]["processed_dir"]
    artifacts_dir = PROJECT_ROOT / params["model"]["artifacts_dir"]
    metrics_dir = PROJECT_ROOT / params["evaluation"]["metrics_dir"]
    figures_dir = PROJECT_ROOT / params["evaluation"]["figures_dir"]

    train_path = processed_dir / "train.parquet"
    val_path = processed_dir / "val.parquet"
    if not train_path.exists() or not val_path.exists():
        raise FileNotFoundError(
            "Splits train.parquet / val.parquet nao encontrados. "
            "Execute primeiro: poetry run python -m src.data_pipeline.split"
        )

    best_path = metrics_dir / "best_hyperparams.json"
    cfg = resolve_model_config(params, best_path, use_best=not args.no_best_tuned)

    df_train = pd.read_parquet(train_path)
    df_val = pd.read_parquet(val_path)

    label_col = params["split"].get("label_column", "label")
    le = LabelEncoder()
    all_labels = sorted(set(df_train[label_col].astype(str)) | set(df_val[label_col].astype(str)))
    le.fit(all_labels)

    x_train = df_train[LANDMARK_COLS].to_numpy(dtype=np.float32)
    y_train = le.transform(df_train[label_col].astype(str))
    x_val = df_val[LANDMARK_COLS].to_numpy(dtype=np.float32)
    y_val = le.transform(df_val[label_col].astype(str))

    aug_copies = int(cfg.get("augmentation_copies", 2))
    if aug_copies > 0:
        x_train, y_train = augment_landmarks(
            x_train, y_train, copies_per_sample=aug_copies, random_seed=seed
        )

    pca_variance = cfg.get("pca_variance", None)
    pca_model: PCA | None = None
    if pca_variance is not None and float(pca_variance) < 1.0:
        pca_model = PCA(n_components=float(pca_variance), svd_solver="full", random_state=seed)
        x_train = pca_model.fit_transform(x_train).astype(np.float32)
        x_val = pca_model.transform(x_val).astype(np.float32)

    device = get_device()
    print(
        f"Treinando MLP campea em {device} | input_dim={x_train.shape[1]} | "
        f"classes={len(le.classes_)} | hidden={cfg.get('hidden_layers', [128, 64])}"
    )

    model, history = train_mlp_model(
        x_train,
        y_train,
        x_val,
        y_val,
        num_classes=len(le.classes_),
        hidden_layers=cfg.get("hidden_layers", [128, 64]),
        dropout=float(cfg.get("dropout", 0.2)),
        activation=str(cfg.get("activation", "relu")),
        learning_rate=float(cfg.get("learning_rate", 1e-3)),
        weight_decay=float(cfg.get("weight_decay", 1e-4)),
        batch_size=int(cfg.get("batch_size", 32)),
        epochs=int(cfg.get("epochs", 100)),
        patience=int(cfg.get("early_stopping_patience", cfg.get("patience", 12))),
        seed=seed,
        device=device,
    )

    val_probs = predict_proba(model, x_val, device=device)
    val_preds = val_probs.argmax(axis=1)
    val_acc = float(accuracy_score(y_val, val_preds))
    val_f1 = float(f1_score(y_val, val_preds, average="macro", zero_division=0))

    # Exportacao dos binarios em models/artifacts/
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "state_dict": model.state_dict(),
        "input_dim": model.input_dim,
        "num_classes": model.num_classes,
        "hidden_layers": model.hidden_layers,
        "dropout": model.dropout,
        "activation": model.activation,
        "classes": le.classes_.tolist(),
    }
    torch.save(checkpoint, artifacts_dir / "mlp_model.pt")

    preprocessor_bundle = {
        "pca": pca_model,
        "preprocessing_params": params["preprocessing"],
        "input_dim": model.input_dim,
    }
    joblib.dump(preprocessor_bundle, artifacts_dir / "preprocessor.joblib")
    joblib.dump(le, artifacts_dir / "label_encoder.joblib")

    # Metricas e curvas de treinamento
    plot_training_curves(history, figures_dir / "training_curves.png")

    metrics_dir.mkdir(parents=True, exist_ok=True)
    train_metrics = {
        "best_epoch": history.best_epoch,
        "epochs_ran": len(history.train_loss),
        "val_accuracy": round(val_acc, 4),
        "val_f1_macro": round(val_f1, 4),
        "final_train_loss": round(history.train_loss[-1], 4),
        "best_val_loss": round(min(history.val_loss), 4),
        "input_dim": model.input_dim,
        "pca_variance": pca_variance,
        "augmentation_copies": aug_copies,
        "hidden_layers": model.hidden_layers,
        "dropout": model.dropout,
        "learning_rate": float(cfg.get("learning_rate", 1e-3)),
    }
    (metrics_dir / "train_metrics.json").write_text(
        json.dumps(train_metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("Treinamento concluido! Artefatos salvos em:", artifacts_dir)
    print(json.dumps(train_metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
