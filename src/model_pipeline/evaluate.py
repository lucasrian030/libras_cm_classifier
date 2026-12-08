"""Avaliacao do modelo MLP campeao no conjunto de teste independente (sem augmentation).

Gera todos os artefatos exigidos na avaliacao de IA e ESI:
- reports/metrics/test_metrics.json (acuracia, precisao/revocacao/F1 macro, por classe e por voluntario)
- reports/metrics/error_analysis.csv (amostras erradas com confianca e classe predita)
- reports/figures/confusion_matrix.png
- reports/figures/per_class_f1.png
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.data_pipeline.preprocess import LANDMARK_COLS
from src.model_pipeline.mlp import HandshapeMLP, predict_proba
from src.utils.config import PROJECT_ROOT, load_params


def load_trained_artifacts(artifacts_dir: Path) -> tuple[HandshapeMLP, dict, object]:
    """Carrega o binario da MLP, o bundle de pre-processamento e o LabelEncoder."""
    ckpt = torch.load(artifacts_dir / "mlp_model.pt", map_location="cpu", weights_only=True)
    model = HandshapeMLP(
        input_dim=ckpt["input_dim"],
        num_classes=ckpt["num_classes"],
        hidden_layers=ckpt["hidden_layers"],
        dropout=ckpt["dropout"],
        activation=ckpt["activation"],
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    preprocessor = joblib.load(artifacts_dir / "preprocessor.joblib")
    label_encoder = joblib.load(artifacts_dir / "label_encoder.joblib")
    return model, preprocessor, label_encoder


def _short_cm_label(cls: str) -> str:
    """Converte 'CM_07' -> '07' para rotulos limpos e horizontais nos eixos."""
    return cls.removeprefix("CM_")


def plot_confusion_matrix(
    cm: np.ndarray, class_names: list[str], output_path: Path
) -> None:
    short_labels = [_short_cm_label(cls) for cls in class_names]
    fig, ax = plt.subplots(figsize=(max(7, len(class_names) * 0.75), max(6, len(class_names) * 0.65)))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=short_labels,
        yticklabels=short_labels,
        ax=ax,
    )
    ax.set_title("Matriz de Confusão — Conjunto de Teste Independente")
    ax.set_xlabel("Configuração de Mão Predita")
    ax.set_ylabel("Configuração de Mão Real")
    plt.xticks(rotation=0, ha="center")
    plt.yticks(rotation=0)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_per_class_f1(report: dict, class_names: list[str], output_path: Path) -> None:
    f1_vals = [report[cls]["f1-score"] for cls in class_names if cls in report]
    labels = [cls for cls in class_names if cls in report]
    short_labels = [_short_cm_label(cls) for cls in labels]

    fig, ax = plt.subplots(figsize=(max(8, len(labels) * 0.7), 4.5))
    bars = ax.bar(short_labels, f1_vals, color="#3b82f6")
    ax.set_ylim(0.0, 1.08)
    ax.set_xlabel("Configuração de Mão")
    ax.set_ylabel("F1-Score")
    ax.set_title("F1-Score por Configuração de Mão (Teste)")
    ax.grid(axis="y", alpha=0.25)
    plt.xticks(rotation=0, ha="center")

    for bar, val in zip(bars, f1_vals):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.02,
            f"{val:.2f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def main() -> None:
    params = load_params()
    processed_dir = PROJECT_ROOT / params["data"]["processed_dir"]
    artifacts_dir = PROJECT_ROOT / params["model"]["artifacts_dir"]
    metrics_dir = PROJECT_ROOT / params["evaluation"]["metrics_dir"]
    figures_dir = PROJECT_ROOT / params["evaluation"]["figures_dir"]

    test_path = processed_dir / "test.parquet"
    if not test_path.exists():
        raise FileNotFoundError(f"Conjunto de teste nao encontrado em {test_path}.")

    model, preprocessor, le = load_trained_artifacts(artifacts_dir)
    df_test = pd.read_parquet(test_path)

    label_col = params["split"].get("label_column", "label")
    group_col = params["split"].get("group_column", "person_id")

    x_test = df_test[LANDMARK_COLS].to_numpy(dtype=np.float32)
    pca = preprocessor.get("pca")
    if pca is not None:
        x_test = pca.transform(x_test).astype(np.float32)

    y_true_str = df_test[label_col].astype(str).to_numpy()
    y_true = le.transform(y_true_str)

    probs = predict_proba(model, x_test)
    y_pred = probs.argmax(axis=1)
    y_pred_str = le.inverse_transform(y_pred)
    confidences = probs.max(axis=1)

    class_names = le.classes_.tolist()
    acc = float(accuracy_score(y_true, y_pred))
    prec_macro = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    rec_macro = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    f1_macro = float(f1_score(y_true, y_pred, average="macro", zero_division=0))

    report = classification_report(
        y_true_str, y_pred_str, labels=class_names, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y_true_str, y_pred_str, labels=class_names)

    # Desempenho por voluntario (alinhado a tabela comentada no main.tex)
    per_person: dict[str, dict[str, float]] = {}
    for pid, grp_idx in df_test.groupby(group_col).groups.items():
        idx_arr = np.asarray(list(grp_idx))
        per_person[str(pid)] = {
            "n_samples": int(len(idx_arr)),
            "accuracy": round(float(accuracy_score(y_true[idx_arr], y_pred[idx_arr])), 4),
            "f1_macro": round(
                float(f1_score(y_true[idx_arr], y_pred[idx_arr], average="macro", zero_division=0)),
                4,
            ),
        }

    # Tabela de erros para analise critica (requisito IA)
    errors_mask = y_true != y_pred
    error_df = pd.DataFrame(
        {
            "person_id": df_test.loc[errors_mask, group_col].astype(str).values,
            "true_label": y_true_str[errors_mask],
            "pred_label": y_pred_str[errors_mask],
            "pred_confidence": np.round(confidences[errors_mask], 4),
        }
    )

    metrics_dir.mkdir(parents=True, exist_ok=True)
    error_df.to_csv(metrics_dir / "error_analysis.csv", index=False)

    test_metrics = {
        "n_test_samples": int(len(df_test)),
        "accuracy": round(acc, 4),
        "precision_macro": round(prec_macro, 4),
        "recall_macro": round(rec_macro, 4),
        "f1_macro": round(f1_macro, 4),
        "n_errors": int(errors_mask.sum()),
        "per_person": per_person,
        "per_class": {
            cls: {
                "precision": round(report[cls]["precision"], 4),
                "recall": round(report[cls]["recall"], 4),
                "f1": round(report[cls]["f1-score"], 4),
                "support": int(report[cls]["support"]),
            }
            for cls in class_names
        },
    }
    (metrics_dir / "test_metrics.json").write_text(
        json.dumps(test_metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    plot_confusion_matrix(cm, class_names, figures_dir / "confusion_matrix.png")
    plot_per_class_f1(report, class_names, figures_dir / "per_class_f1.png")

    print("Avaliacao no conjunto de teste concluida:")
    print(
        f"Acuracia={acc:.4f} | Precisao(M)={prec_macro:.4f} | "
        f"Revocacao(M)={rec_macro:.4f} | F1(M)={f1_macro:.4f} | Erros={int(errors_mask.sum())}"
    )


if __name__ == "__main__":
    main()
