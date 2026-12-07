# Guia de Avaliação — Engenharia de Sistemas Inteligentes (ESI — CK0444)

Documento dedicado à disciplina de **Engenharia de Sistemas Inteligentes (CK0444)** — Prof. Lincoln S. Rocha (UFC, 2026.2).

---

## Equipe (ESI)

| Integrante | Contribuições Principais |
|---|---|
| **Lucas Rian de Sousa Pereira** | Pipeline de dados, pipeline de modelos, API FastAPI, DVC/DagsHub e deploy Docker/Render |
| **Naiely da Silva Pinto** | Coleta e validação do dataset, documentação do recorte, testes e apresentação |

---

## Links da Demonstração e Artefatos

- **Aplicação Web em Produção (consumindo a API ao vivo):** https://libras-cm-classifier.onrender.com/
- **Documentação Interativa da API (Swagger / OpenAPI):** https://libras-cm-classifier.onrender.com/docs
- **Health Check:** https://libras-cm-classifier.onrender.com/health
- **Web App Coletor de Dados (GitHub Pages):** https://lucasrian030.github.io/libras_cm_classifier/
- **Repositório de Código (GitHub):** https://github.com/lucasrian030/libras_cm_classifier
- **Versionamento de Dados e Binários (DVC / DagsHub):** https://dagshub.com/lucasrian030/libras_cm_classifier

> **Aviso (Render Free Tier):** o container hiberna após 15 min de inatividade e leva ~30–50s para acordar na primeira requisição.

---

## Mapa dos 3 Módulos Exigidos

### 1. Módulo de Pipeline de Dados (`src/data_pipeline/` + `collector_app/`)
Responsável pela coleta, limpeza, tratamento geométrico, auditoria e divisão sem vazamento dos dados:
- **[`collector_app/`](../collector_app/):** aplicação web estática hospedada no GitHub Pages executando `MediaPipe Hand Landmarker` 100% no navegador (LGPD — sem envio de imagens/rostos), com controles de qualidade em tempo real e persistência no Supabase (RLS `INSERT`-only).
- **[`src/data_pipeline/collect.py`](../src/data_pipeline/collect.py):** sincroniza as amostras do Supabase (ou coleta local via webcam) para `data/raw/landmarks_raw.parquet` (2.700 amostras válidas, 9 voluntários, 225 por classe).
- **[`src/data_pipeline/preprocess.py`](../src/data_pipeline/preprocess.py):** limpeza, correção de `aspect_ratio`, translação do pulso para a origem, canonização de lateralidade (mão esquerda espelhada) e normalização de escala 3D (pulso `0` → base do médio `9`), sem `StandardScaler` para preservar a topologia da mão.
- **[`src/data_pipeline/audit.py`](../src/data_pipeline/audit.py):** auditoria de consistência geométrica e detecção de suspeitas de ruído de rotulagem (`reports/metrics/data_audit_summary.json`).
- **[`src/data_pipeline/split.py`](../src/data_pipeline/split.py):** divisão estritamente agrupada por `person_id` (7 voluntários em `train_val` = 2.100 amostras; 2 voluntários inéditos em `test` = 600 amostras).
- **Racional documentado do recorte de dados:** [`docs/dataset_rationale.md`](dataset_rationale.md) e manifesto estruturado em [`data/dataset_manifest.json`](../data/dataset_manifest.json).

### 2. Módulo de Pipeline de Modelos (`src/model_pipeline/`)
Responsável pelos experimentos com candidatos, treinamento do modelo campeão e exportação dos artefatos binários:
- **[`src/model_pipeline/experiments.py`](../src/model_pipeline/experiments.py):** executa **24 configurações candidatas** em validação cruzada **Leave-One-Subject-Out (LOSO, 7 folds)** sobre os 7 voluntários de `train_val`, variando arquitetura da MLP, `dropout`, `learning_rate`, PCA (`None`, `0.95`, `0.99`) e data augmentation 3D (`augmentation.py`). Resultados completos em [`reports/metrics/experiments_loso.csv`](../reports/metrics/experiments_loso.csv).
  - **Configuração campeã (LOSO):** `HandshapeMLP [128, 64]`, `BatchNorm1d`, `ReLU`, `dropout=0.30`, `lr=0.001`, **sem PCA** (63 features) → **F1 Macro = 88,53% ± 9,73%**.
- **[`src/model_pipeline/train.py`](../src/model_pipeline/train.py):** treina a configuração campeã sobre o split de desenvolvimento (`6` voluntários em `train` = 1.800 / `1` em `val` = 300 para *early stopping* e *LR scheduling*) e exporta os binários versionados via DVC (descritos em [`models/model_manifest.json`](../models/model_manifest.json)):
  - `models/artifacts/mlp_model.pt`
  - `models/artifacts/preprocessor.joblib`
  - `models/artifacts/label_encoder.joblib`
- **[`src/model_pipeline/evaluate.py`](../src/model_pipeline/evaluate.py):** avalia o binário final nos 2 voluntários inéditos de `test` (**Acurácia = 92,17%**, **F1 Macro = 91,95%**), gerando [`reports/metrics/test_metrics.json`](../reports/metrics/test_metrics.json), matriz de confusão e análise de erros.

### 3. Módulo de Serviço (`src/service/`)
Serviço REST que encapsula o binário treinado e expõe demonstração prática em tempo real:
- **[`src/service/app.py`](../src/service/app.py)** e **[`src/service/schemas.py`](../src/service/schemas.py):** API **FastAPI** com validação Pydantic:
  - `GET /health` — verifica saúde do serviço e se `mlp_model.pt` está carregado.
  - `GET /model-info` — retorna metadados da arquitetura MLP e as 12 classes suportadas.
  - `POST /predict` — recebe 21 landmarks 3D (63 floats), `hand_side` e `aspect_ratio`, aplica o pré-processamento e retorna `predicted_class`, `confidence` e `probabilities`.
  - `GET /docs` — Swagger UI interativo.
- **[`src/service/static/`](../src/service/static/):** aplicação web de predição em tempo real (webcam + MediaPipe no navegador → `POST /predict`), incluindo modal interativo com as 12 configurações reconhecidas.
- **[`src/service/demo_client.py`](../src/service/demo_client.py):** cliente CLI alternativo em OpenCV + MediaPipe consumindo a API localmente.

---

## Engenharia, Versionamento e Qualidade

| Prática | Implementação no Projeto |
|---|---|
| **Versionamento de Código** | Git + GitHub (`main`) |
| **Versionamento de Dados e Modelos** | DVC ([`dvc.yaml`](../dvc.yaml), [`dvc.lock`](../dvc.lock), `data/raw/landmarks_raw.parquet.dvc`) com remote no DagsHub ([`.dvc/config`](../.dvc/config)) |
| **Gestão de Dependências** | Poetry ([`pyproject.toml`](../pyproject.toml) + [`poetry.lock`](../poetry.lock)) |
| **Testes Automatizados** | 11 testes em `pytest` ([`tests/`](../tests/)) cobrindo normalização geométrica, split sem vazamento e endpoints da API |
| **Deploy Containerizado (CI/CD)** | [`Dockerfile`](../Dockerfile) (PyTorch CPU-only enxuto), [`render.yaml`](../render.yaml) e [`scripts/start_service.py`](../scripts/start_service.py) (baixa os 3 artefatos via `dvc pull` no boot) |
| **Visão Arquitetural** | [`docs/architecture.md`](architecture.md) |
