"""Arquitetura MLP (PyTorch) e utilitarios de treino/inferencia com suporte a GPU/CPU."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def get_device() -> torch.device:
    """Seleciona GPU (CUDA no Colab/PC) automaticamente, com fallback para CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class HandshapeMLP(nn.Module):
    """Rede Multi-Layer Perceptron para classificacao de configuracoes de maos em Libras."""

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        hidden_layers: Sequence[int] = (128, 64),
        dropout: float = 0.2,
        activation: str = "relu",
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.hidden_layers = list(hidden_layers)
        self.dropout = float(dropout)
        self.activation = activation

        act_cls = nn.GELU if activation.lower() == "gelu" else nn.ReLU
        layers: list[nn.Module] = []
        prev_dim = input_dim

        for h_dim in hidden_layers:
            layers.append(nn.Linear(prev_dim, h_dim))
            layers.append(nn.BatchNorm1d(h_dim))
            layers.append(act_cls())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            prev_dim = h_dim

        layers.append(nn.Linear(prev_dim, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@dataclass
class TrainHistory:
    train_loss: list[float]
    val_loss: list[float]
    train_f1: list[float]
    val_f1: list[float]
    best_epoch: int
    best_val_f1: float


def train_mlp_model(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    num_classes: int,
    hidden_layers: Sequence[int] = (128, 64),
    dropout: float = 0.2,
    activation: str = "relu",
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-4,
    batch_size: int = 32,
    epochs: int = 100,
    patience: int = 12,
    seed: int = 42,
    device: torch.device | None = None,
) -> tuple[HandshapeMLP, TrainHistory]:
    """Treina uma HandshapeMLP com AdamW, ReduceLROnPlateau e Early Stopping por F1 Macro."""
    set_seed(seed)
    device = device or get_device()

    model = HandshapeMLP(
        input_dim=x_train.shape[1],
        num_classes=num_classes,
        hidden_layers=hidden_layers,
        dropout=dropout,
        activation=activation,
    ).to(device)

    train_ds = TensorDataset(
        torch.tensor(x_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long),
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)

    x_val_t = torch.tensor(x_val, dtype=torch.float32, device=device)
    y_val_t = torch.tensor(y_val, dtype=torch.long, device=device)
    x_train_eval_t = torch.tensor(x_train, dtype=torch.float32, device=device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=max(3, patience // 3)
    )

    best_val_f1 = -1.0
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    no_improve = 0

    history = TrainHistory(
        train_loss=[], val_loss=[], train_f1=[], val_f1=[], best_epoch=0, best_val_f1=0.0
    )

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        total_items = 0

        for xb, yb in train_loader:
            if len(xb) == 1:
                continue  # BatchNorm1d requer batch >= 2 em modo treino
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * len(xb)
            total_items += len(xb)

        epoch_train_loss = running_loss / max(1, total_items)

        model.eval()
        with torch.no_grad():
            val_logits = model(x_val_t)
            val_loss = float(criterion(val_logits, y_val_t).item())
            val_preds = val_logits.argmax(dim=1).cpu().numpy()
            val_f1 = float(f1_score(y_val, val_preds, average="macro", zero_division=0))

            train_preds = model(x_train_eval_t).argmax(dim=1).cpu().numpy()
            train_f1 = float(f1_score(y_train, train_preds, average="macro", zero_division=0))

        history.train_loss.append(epoch_train_loss)
        history.val_loss.append(val_loss)
        history.train_f1.append(train_f1)
        history.val_f1.append(val_f1)
        scheduler.step(val_f1)

        if val_f1 > best_val_f1 + 1e-4:
            best_val_f1 = val_f1
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    history.best_epoch = best_epoch
    history.best_val_f1 = best_val_f1
    return model.cpu(), history


@torch.no_grad()
def predict_proba(model: HandshapeMLP, x: np.ndarray, device: torch.device | None = None) -> np.ndarray:
    """Retorna probabilidades softmax (N, num_classes)."""
    device = device or torch.device("cpu")
    model = model.to(device)
    model.eval()
    x_t = torch.tensor(x, dtype=torch.float32, device=device)
    logits = model(x_t)
    probs = torch.softmax(logits, dim=1)
    return probs.cpu().numpy()


def load_trained_artifacts(artifacts_dir: Path) -> tuple[HandshapeMLP, dict[str, Any], Any]:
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

