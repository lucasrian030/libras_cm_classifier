"""Auditoria de qualidade e deteccao de ruido de rotulo por (person_id, label).

Analisa data/interim/landmarks_clean.parquet (ja normalizado geometricamente) para:
1. Calcular o centroide geometrico de cada CM (a partir de voluntarios de referencia
   --gold-persons ou via leave-one-person-out para evitar contaminacao).
2. Identificar pares (person_id, label) suspeitos quando:
   - A pose media do voluntario esta mais proxima do centroide de OUTRA classe;
   - A distancia ao proprio centroide e um outlier (z-score robusto > limiar);
   - A classe tem poucas amostras validas (< min_samples).
3. Gerar relatorios em reports/metrics/ e uma grade visual comparando os esqueletos
   2D (100% anonimos) dos casos suspeitos com a referencia em reports/figures/.

Uso:
    poetry run python -m src.data_pipeline.audit
    poetry run python -m src.data_pipeline.audit --gold-persons P_grupo1 P_grupo2
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data_pipeline.preprocess import LANDMARK_COLS, NUM_LANDMARKS
from src.utils.config import PROJECT_ROOT, load_params

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]


def compute_centroids(
    df: pd.DataFrame,
    gold_persons: list[str] | None = None,
    exclude_person: str | None = None,
) -> dict[str, np.ndarray]:
    """Calcula o vetor medio (63D) de cada classe."""
    ref = df
    if gold_persons:
        gold_subset = df[df["person_id"].isin(gold_persons)]
        if not gold_subset.empty:
            ref = gold_subset
    elif exclude_person is not None:
        other = df[df["person_id"] != exclude_person]
        if not other.empty:
            ref = other

    centroids: dict[str, np.ndarray] = {}
    for label, group in ref.groupby("label"):
        centroids[str(label)] = group[LANDMARK_COLS].to_numpy(dtype=np.float64).mean(axis=0)
    return centroids


def audit_dataset(
    df: pd.DataFrame,
    gold_persons: list[str] | None = None,
    min_samples_per_class: int = 15,
    outlier_z_threshold: float = 2.5,
) -> pd.DataFrame:
    """Audita cada par (person_id, label) quanto a consistencia geometrica."""
    rows: list[dict] = []

    for (person_id, label), grp in df.groupby(["person_id", "label"]):
        centroids = compute_centroids(
            df,
            gold_persons=gold_persons,
            exclude_person=None if gold_persons else str(person_id),
        )
        if str(label) not in centroids:
            continue

        samples = grp[LANDMARK_COLS].to_numpy(dtype=np.float64)
        mean_pose = samples.mean(axis=0)

        own_centroid = centroids[str(label)]
        mean_dist_own = float(np.linalg.norm(samples - own_centroid, axis=1).mean())
        pose_dist_own = float(np.linalg.norm(mean_pose - own_centroid))

        nearest_label = str(label)
        nearest_dist = pose_dist_own
        for other_label, other_centroid in centroids.items():
            dist = float(np.linalg.norm(mean_pose - other_centroid))
            if dist < nearest_dist:
                nearest_dist = dist
                nearest_label = other_label

        rows.append(
            {
                "person_id": str(person_id),
                "label": str(label),
                "n_samples": int(len(samples)),
                "mean_dist_own": round(mean_dist_own, 4),
                "pose_dist_own": round(pose_dist_own, 4),
                "nearest_label": nearest_label,
                "pose_dist_nearest": round(nearest_dist, 4),
                "misaligned_class": nearest_label != str(label),
            }
        )

    audit_df = pd.DataFrame(rows)
    if audit_df.empty:
        return audit_df

    # Z-score robusto (mediana + MAD) por classe para detectar outliers geometricos
    z_scores = np.zeros(len(audit_df), dtype=np.float64)
    for label, idxs in audit_df.groupby("label").groups.items():
        vals = audit_df.loc[idxs, "mean_dist_own"].to_numpy(dtype=np.float64)
        med = float(np.median(vals))
        mad = float(np.median(np.abs(vals - med)))
        scale = 1.4826 * mad if mad > 1e-6 else float(np.std(vals))
        if scale > 1e-6:
            z_scores[audit_df.index.get_indexer(idxs)] = (vals - med) / scale

    audit_df["robust_z"] = np.round(z_scores, 3)

    reasons: list[str] = []
    for _, row in audit_df.iterrows():
        flags: list[str] = []
        if row["misaligned_class"]:
            flags.append(f"mais_proximo_de_{row['nearest_label']}")
        if row["robust_z"] > outlier_z_threshold:
            flags.append(f"outlier_dist(z={row['robust_z']:.2f})")
        if row["n_samples"] < min_samples_per_class:
            flags.append(f"poucas_amostras({row['n_samples']})")
        reasons.append("; ".join(flags) if flags else "OK")

    audit_df["status"] = ["SUSPECT" if r != "OK" else "OK" for r in reasons]
    audit_df["reason"] = reasons
    return audit_df.sort_values(
        by=["status", "misaligned_class", "robust_z"],
        ascending=[False, False, False],
    ).reset_index(drop=True)


def _draw_skeleton(ax: plt.Axes, vec63: np.ndarray, color: str, label: str) -> None:
    pts = vec63.reshape(NUM_LANDMARKS, 3)
    xs, ys = pts[:, 0], -pts[:, 1]  # inverte y para ficar na orientacao natural da mao
    for a, b in HAND_CONNECTIONS:
        ax.plot([xs[a], xs[b]], [ys[a], ys[b]], color=color, linewidth=1.8, alpha=0.85)
    ax.scatter(xs, ys, color=color, s=18, label=label, zorder=3)


def plot_suspect_skeletons(
    df: pd.DataFrame,
    audit_df: pd.DataFrame,
    output_path: Path,
    gold_persons: list[str] | None = None,
    max_plots: int = 12,
) -> None:
    """Plota grade comparando o esqueleto medio dos casos suspeitos com a referencia."""
    suspects = audit_df[audit_df["status"] == "SUSPECT"].head(max_plots)
    if suspects.empty:
        return

    global_centroids = compute_centroids(df, gold_persons=gold_persons)
    n = len(suspects)
    cols = min(3, n)
    rows = int(np.ceil(n / cols))

    fig, axes = plt.subplots(rows, cols, figsize=(4.5 * cols, 4.2 * rows))
    axes_list = np.atleast_1d(axes).ravel()

    for ax, (_, srow) in zip(axes_list, suspects.iterrows()):
        pid = srow["person_id"]
        lbl = srow["label"]
        subset = df[(df["person_id"] == pid) & (df["label"] == lbl)]
        mean_pose = subset[LANDMARK_COLS].to_numpy(dtype=np.float64).mean(axis=0)
        ref_pose = global_centroids[lbl]

        _draw_skeleton(ax, ref_pose, color="#10b981", label=f"Referencia ({lbl})")
        _draw_skeleton(ax, mean_pose, color="#ef4444", label=f"Voluntario ({pid})")
        ax.set_title(f"{pid} | {lbl}\n{srow['reason']}", fontsize=9)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=7, loc="best")

    for ax in axes_list[n:]:
        ax.axis("off")

    fig.suptitle("Auditoria Visual (Esqueletos 2D Anonimos — Suspeitos vs. Referencia)", fontsize=12)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Auditoria de qualidade dos landmarks coletados.")
    parser.add_argument(
        "--gold-persons",
        nargs="*",
        default=None,
        help="Lista opcional de person_id verificados (do grupo) para usar como referencia.",
    )
    parser.add_argument("--min-samples", type=int, default=15)
    parser.add_argument("--z-threshold", type=float, default=2.5)
    args = parser.parse_args()

    params = load_params()
    clean_path = PROJECT_ROOT / params["data"]["interim_dir"] / "landmarks_clean.parquet"
    metrics_dir = PROJECT_ROOT / params["evaluation"]["metrics_dir"]
    figures_dir = PROJECT_ROOT / params["evaluation"]["figures_dir"]

    if not clean_path.exists():
        raise FileNotFoundError(
            f"Arquivo nao encontrado: {clean_path}. "
            "Execute primeiro: poetry run python -m src.data_pipeline.preprocess"
        )

    df = pd.read_parquet(clean_path)
    audit_df = audit_dataset(
        df,
        gold_persons=args.gold_persons,
        min_samples_per_class=args.min_samples,
        outlier_z_threshold=args.z_threshold,
    )

    metrics_dir.mkdir(parents=True, exist_ok=True)
    csv_out = metrics_dir / "data_audit.csv"
    json_out = metrics_dir / "data_audit_summary.json"
    fig_out = figures_dir / "audit_suspects.png"

    audit_df.to_csv(csv_out, index=False)

    suspects = audit_df[audit_df["status"] == "SUSPECT"]
    summary = {
        "total_samples": int(len(df)),
        "total_volunteers": int(df["person_id"].nunique()),
        "total_classes": int(df["label"].nunique()),
        "total_pairs_audited": int(len(audit_df)),
        "suspect_pairs_count": int(len(suspects)),
        "suspect_pairs": suspects[["person_id", "label", "nearest_label", "reason"]].to_dict(
            orient="records"
        ),
    }
    json_out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    if not suspects.empty:
        plot_suspect_skeletons(df, audit_df, fig_out, gold_persons=args.gold_persons)
        print(f"ATENCÃO: {len(suspects)} par(es) (person_id, label) sinalizados como SUSPECT.")
        print(suspects[["person_id", "label", "n_samples", "nearest_label", "reason"]].to_string(index=False))
        print(f"\nGrade visual salva em: {fig_out}")
    else:
        print("Nenhum par (person_id, label) suspeito encontrado!")

    print(f"Relatorio completo salvo em: {csv_out}")
    print(f"Resumo salvo em: {json_out}")


if __name__ == "__main__":
    main()
