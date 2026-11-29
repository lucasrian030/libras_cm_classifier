"""Sincronizacao e ingestao dos landmarks coletados para data/raw/.

Suporta duas fontes de ingestao:
1. --sync: baixa todas as amostras coletadas no Supabase (usando SUPABASE_URL e
   SUPABASE_SERVICE_ROLE_KEY definidos no .env) e salva em data/raw/landmarks_raw.parquet.
2. --from-json <caminho>: importa um arquivo .json de backup exportado pelo Web App
   (ou uma pasta contendo varios .json) para data/raw/landmarks_raw.parquet.

Uso:
    poetry run python -m src.data_pipeline.collect --sync
    poetry run python -m src.data_pipeline.collect --from-json caminho/para/backup.json
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from src.utils.config import PROJECT_ROOT, load_params

NUM_LANDMARKS = 21


def load_dotenv_file(dotenv_path: Path = PROJECT_ROOT / ".env") -> None:
    """Carrega variaveis simples KEY=VALUE de .env sem depender de pacote externo."""
    if not dotenv_path.exists():
        return
    for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def flatten_sample(row: dict[str, Any]) -> dict[str, Any] | None:
    """Converte um registro com 21 landmarks [{x,y,z}, ...] em linha tabular (63 features)."""
    landmarks = row.get("landmarks")
    if not isinstance(landmarks, list) or len(landmarks) != NUM_LANDMARKS:
        return None

    flat: dict[str, Any] = {
        "sample_id": row.get("id"),
        "created_at": row.get("created_at"),
        "person_id": row.get("person_id"),
        "session_id": row.get("session_id"),
        "label": row.get("label"),
        "hand_side": row.get("hand_side"),
        "detection_confidence": row.get("detection_confidence"),
        "aspect_ratio": row.get("aspect_ratio"),
        "device_type": row.get("device_type"),
    }

    for idx, pt in enumerate(landmarks):
        flat[f"x{idx}"] = float(pt["x"])
        flat[f"y{idx}"] = float(pt["y"])
        flat[f"z{idx}"] = float(pt["z"])

    return flat


def fetch_all_from_supabase(
    supabase_url: str,
    service_role_key: str,
    table: str = "landmark_samples",
    page_size: int = 1000,
) -> list[dict[str, Any]]:
    """Baixa todos os registros da tabela do Supabase com paginacao via header Range."""
    base_url = supabase_url.rstrip("/")
    if base_url.lower().endswith("/rest/v1"):
        base_url = base_url[:-8]
    endpoint = f"{base_url}/rest/v1/{table}"
    headers = {
        "apikey": service_role_key,
        "Accept": "application/json",
    }
    if service_role_key.startswith("eyJ"):
        headers["Authorization"] = f"Bearer {service_role_key}"

    rows: list[dict[str, Any]] = []
    offset = 0

    while True:
        page_headers = {**headers, "Range": f"{offset}-{offset + page_size - 1}"}
        resp = requests.get(
            endpoint,
            headers=page_headers,
            params={"select": "*", "order": "id.asc"},
            timeout=30,
        )
        resp.raise_for_status()
        batch = resp.json()
        if not batch:
            break
        rows.extend(batch)
        if len(batch) < page_size:
            break
        offset += page_size

    return rows


def load_samples_from_json(path: Path) -> list[dict[str, Any]]:
    """Carrega amostras de um arquivo .json ou diretorio de backups .json do Web App."""
    files = sorted(path.glob("*.json")) if path.is_dir() else [path]
    rows: list[dict[str, Any]] = []
    for file_path in files:
        payload = json.loads(file_path.read_text(encoding="utf-8"))
        if isinstance(payload, dict) and "samples" in payload:
            rows.extend(payload["samples"])
        elif isinstance(payload, list):
            rows.extend(payload)
    return rows


def save_raw_dataset(rows: list[dict[str, Any]], output_path: Path) -> pd.DataFrame:
    """Achata os landmarks, valida e salva o dataset bruto em Parquet."""
    records = [rec for row in rows if (rec := flatten_sample(row)) is not None]
    if not records:
        raise ValueError("Nenhuma amostra valida de 21 landmarks foi encontrada.")

    df = pd.DataFrame(records)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path, index=False)

    print(f"Dataset bruto salvo em: {output_path}")
    print(f"Total de amostras validas: {len(df)} (descartadas: {len(rows) - len(df)})")
    print(f"Voluntarios distintos (person_id): {df['person_id'].nunique()}")
    print("\nDistribuicao por classe:")
    print(df["label"].value_counts().sort_index().to_string())
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingestao de landmarks coletados para data/raw/.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--sync", action="store_true", help="Sincroniza amostras do Supabase.")
    group.add_argument("--from-json", type=Path, help="Importa backup(s) .json do Web App.")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Caminho de saida (.parquet). Padrao: data/raw/landmarks_raw.parquet.",
    )
    args = parser.parse_args()

    params = load_params()
    default_out = PROJECT_ROOT / params["data"]["raw_dir"] / "landmarks_raw.parquet"
    output_path = args.output or default_out

    if args.sync:
        load_dotenv_file()
        supabase_url = os.getenv("SUPABASE_URL", "").strip()
        service_key = os.getenv("SUPABASE_SERVICE_ROLE_KEY", "").strip()
        table = os.getenv("SUPABASE_TABLE", "landmark_samples").strip()
        if not supabase_url or not service_key:
            raise RuntimeError(
                "Defina SUPABASE_URL e SUPABASE_SERVICE_ROLE_KEY no arquivo .env antes de usar --sync."
            )
        rows = fetch_all_from_supabase(supabase_url, service_key, table=table)
    else:
        rows = load_samples_from_json(args.from_json)

    save_raw_dataset(rows, output_path)


if __name__ == "__main__":
    main()
