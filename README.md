# Classificação de Configurações de Mãos em Libras com Landmarks 3D e MLP

Projeto unificado desenvolvido para as disciplinas de **Engenharia de Sistemas Inteligentes (ESI — CK0444)** e **Inteligência Artificial (IA)** — Departamento de Computação, Universidade Federal do Ceará (UFC), Semestre 2026.2.

---

## Links Rápidos (Aplicações no Ar e Artefatos)

| Recurso | Link |
|---|---|
| **Aplicação Web de Predição ao Vivo (API + Webcam)** | https://libras-cm-classifier.onrender.com/ |
| **Documentação Interativa da API (Swagger / OpenAPI)** | https://libras-cm-classifier.onrender.com/docs |
| **Health Check da API** | https://libras-cm-classifier.onrender.com/health |
| **Aplicação Web de Coleta de Dados (GitHub Pages)** | https://lucasrian030.github.io/libras_cm_classifier/ |
| **Repositório de Código (GitHub)** | https://github.com/lucasrian030/libras_cm_classifier |
| **Versionamento de Dados e Modelos (DVC / DagsHub)** | https://dagshub.com/lucasrian030/libras_cm_classifier |

> **Nota sobre o servidor gratuito (Render Free Tier):** a instância hiberna após 15 minutos de inatividade e leva ~30–50 segundos para acordar na primeira requisição.

---

## Guia Rápido para Avaliação dos Professores

### Para o Prof. de Engenharia de Sistemas Inteligentes (ESI — CK0444)

O sistema foi arquitetado exatamente nos **3 módulos independentes** especificados, com reprodutibilidade ponta a ponta via **Git + DVC + Poetry + Docker**:

| Requisito de ESI | Onde encontrar no repositório |
|---|---|
| **1. Módulo de Pipeline de Dados** (extração, limpeza, tratamento, carga e recorte documentado) | Código: [`src/data_pipeline/`](src/data_pipeline/) (`collect.py`, `preprocess.py`, `audit.py`, `split.py`) + coletor web [`collector_app/`](collector_app/)<br>Racional do recorte: [`docs/dataset_rationale.md`](docs/dataset_rationale.md) |
| **2. Módulo de Pipeline de Modelos** (experimentos com candidatos, treino do campeão e geração de binário) | Código: [`src/model_pipeline/`](src/model_pipeline/) (`experiments.py`, `train.py`, `evaluate.py`, `mlp.py`, `augmentation.py`)<br>Experimentos (24 configs LOSO): [`reports/metrics/experiments_loso.csv`](reports/metrics/experiments_loso.csv)<br>Binário campeão (DVC): `models/artifacts/mlp_model.pt`, `preprocessor.joblib`, `label_encoder.joblib` |
| **3. Módulo de Serviço (API + Demonstração)** | Código: [`src/service/`](src/service/) (`app.py`, `schemas.py`, `demo_client.py`, `static/`)<br>Demo ao vivo: https://libras-cm-classifier.onrender.com/ e `/docs`<br>Deploy containerizado: [`Dockerfile`](Dockerfile), [`render.yaml`](render.yaml), [`scripts/start_service.py`](scripts/start_service.py) |
| **Orquestração, Versionamento e Testes** | Pipeline DVC: [`dvc.yaml`](dvc.yaml) e [`dvc.lock`](dvc.lock) (remote no DagsHub em [`.dvc/config`](.dvc/config))<br>Dependências: [`pyproject.toml`](pyproject.toml) + [`poetry.lock`](poetry.lock)<br>Testes automatizados (`pytest`): [`tests/`](tests/) (11 testes cobrindo pré-processamento, split sem vazamento e API) |

### Para o Prof. de Inteligência Artificial (IA)

| Requisito de IA | Onde encontrar no repositório |
|---|---|
| **1. Problema e Originalidade do Dataset** (sem dataset público equivalente) | 12 Configurações de Mãos (CMs) **não-alfabéticas** de Libras baseadas em Ferraz (2019) / Felipe & Monteiro (2001). Justificativa completa em [`docs/dataset_rationale.md`](docs/dataset_rationale.md). |
| **2. Construção do Dataset, Tamanho e Ética (LGPD)** | **2.700 amostras válidas** (225/classe, 0,00% de descarte) de **9 voluntários distintos** (superando o mínimo de 1.000 amostras). MediaPipe roda 100% no navegador do voluntário — nenhuma foto/rosto ou dado pessoal é salvo. Coletor: [`collector_app/`](collector_app/). |
| **3. Divisão sem Vazamento** | Agrupamento estrito por `person_id` em [`src/data_pipeline/split.py`](src/data_pipeline/split.py) e [`reports/metrics/split_summary.json`](reports/metrics/split_summary.json): **6 voluntários para treino (1.800)**, **1 para validação (300)** e **2 totalmente inéditos para teste (600)**, além de validação cruzada **LOSO (7 folds)** na seleção de hiperparâmetros. |
| **4. Arquitetura MLP, Treinamento e Código** | PyTorch `HandshapeMLP` ([`src/model_pipeline/mlp.py`](src/model_pipeline/mlp.py)), tuning LOSO ([`src/model_pipeline/experiments.py`](src/model_pipeline/experiments.py)), treino campeão ([`src/model_pipeline/train.py`](src/model_pipeline/train.py)) e notebook de reprodução em GPU ([`notebooks/colab_train_pipeline.ipynb`](notebooks/colab_train_pipeline.ipynb)). |
| **5. Resultados, Curvas, Matriz de Confusão e Análise de Erros** | Métricas de teste: **92,17% de Acurácia** e **91,95% de F1 Macro** em [`reports/metrics/test_metrics.json`](reports/metrics/test_metrics.json). Erros detalhados (47 amostras): [`reports/metrics/error_analysis.csv`](reports/metrics/error_analysis.csv). Gráficos abaixo e em [`reports/figures/`](reports/figures/). |

---

## 1. Problema e Dataset Próprio

### Motivação
A maioria dos datasets públicos de língua de sinais (Kaggle, UCI, Hugging Face) concentra-se na datilologia estática (alfabeto A–Z, principalmente ASL). Em **Libras**, porém, grande parte do léxico utiliza **Configurações de Mãos (CMs) não-alfabéticas** como parâmetro fonológico.

Selecionamos **12 CMs não-alfabéticas de alta produtividade lexical** (Ferraz, 2019), incluindo **pares mínimos geométricos** intencionais (`CM_14`/`CM_15`/`CM_18`, `CM_27`/`CM_28`, `CM_36`/`CM_37`, `CM_46`/`CM_63`/`CM_64`) para desafiar o modelo e enriquecer a análise de erros.

### Coleta Ética (LGPD) e Pré-processamento Geométrico
- **Coleta via Web App ([`collector_app/`](collector_app/)):** executa o `MediaPipe Hand Landmarker` (21 pontos 3D = 63 features) **localmente no navegador** do voluntário, mediante termo de consentimento. Apenas vetores numéricos e um `person_id` aleatório anônimo são enviados ao banco (Supabase com RLS restrito a `INSERT`).
- **Controles de qualidade em tempo real:** moldura central segura, tamanho mínimo de palma (`scale2d >= 0.08`), guarda de profundidade no eixo `z` (`|z9 - z0| / scale <= 0.65`) e protocolo de 5 rodadas × 5 amostras por classe (25/classe/voluntário) com pausa para remontar a mão e variar levemente a orientação.
- **Normalização puramente geométrica ([`src/data_pipeline/preprocess.py`](src/data_pipeline/preprocess.py)):**
  1. Correção da razão de aspecto da webcam (`aspect_ratio`);
  2. Translação colocando o pulso (marco `0`) na origem `(0, 0, 0)`;
  3. Canonização de lateralidade (mão esquerda espelhada em `x -> -x` para unificar com a mão direita);
  4. Normalização de escala pela distância euclidiana 3D entre o pulso (marco `0`) e a base do dedo médio (marco `9`).
  - *Decisão metodológica:* **não utilizamos `StandardScaler`** para não distorcer a geometria 3D real da mão ao equalizar variâncias de micro e macromovimentos.

### Resumo do Dataset e Split Sem Vazamento

| Partição | Voluntários (`person_id`) | Amostras | Proporção |
|---|---|---:|---:|
| **Treino** | 6 voluntários (`P_1858c05b`, `P_52162836`, `P_68d548f1`, `P_890a20ce`, `P_bbd8fb62`, `P_f8e60210`) | 1.800 | 66,7% |
| **Validação** | 1 voluntário (`P_e3de6408`) | 300 | 11,1% |
| **Teste (independente)** | 2 voluntários inéditos (`P_117f6c97`, `P_5c65aabd`) | 600 | 22,2% |
| **Total** | **9 voluntários** (225 amostras/classe, perfeitamente balanceado) | **2.700** | **100%** |

---

## 2. Pipeline de Modelos e Resultados

### Seleção de Hiperparâmetros (Validação Cruzada LOSO — 7 Folds)
Foram avaliadas **24 configurações candidatas** em validação cruzada **Leave-One-Subject-Out (LOSO)** sobre os 7 voluntários de `train_val` (2.100 amostras), variando arquitetura da MLP, `dropout`, `learning_rate`, uso de PCA (`None`, `0.95`, `0.99`) e data augmentation geométrico 3D (`0` ou `2` cópias).

- **Modelo Campeão:** `HandshapeMLP` com camadas ocultas `[128, 64]`, `BatchNorm1d`, ativação `ReLU`, `dropout = 0.30`, `AdamW` (`lr = 0.001`, `weight_decay = 1e-4`), **sem PCA (todas as 63 features geométricas)** e `augmentation_copies = 0`.
- **Desempenho médio em LOSO (7 folds):** **F1 Macro = 88,53% ± 9,73%** | **Acurácia = 88,76%**.
- *Achado importante:* manter as 63 coordenadas normalizadas **sem PCA** superou consistentemente PCA 95% e 99%, preservando diferenças sutis nas pontas dos dedos essenciais para pares mínimos.

### Avaliação Final no Conjunto de Teste Independente (2 Voluntários Inéditos — 600 Amostras)

| Métrica | Resultado no Teste |
|---|---:|
| **Acurácia** | **92,17%** |
| **Precisão (Macro)** | **92,89%** |
| **Recall (Macro)** | **92,17%** |
| **F1-Score (Macro)** | **91,95%** |
| **Total de Erros** | **47 / 600** |
| Voluntário `P_117f6c97` (300 amostras) | Acurácia 93,33% \| F1 Macro 92,49% |
| Voluntário `P_5c65aabd` (300 amostras) | Acurácia 91,00% \| F1 Macro 90,02% |

### Curvas de Treinamento, Matriz de Confusão e F1 por Classe

![Curvas de Treinamento](reports/figures/training_curves.png)

![Matriz de Confusão](reports/figures/confusion_matrix.png)

![F1-Score por Classe](reports/figures/per_class_f1.png)

### Análise Crítica de Erros
Cinco classes atingiram **F1 = 100%** no conjunto de teste (`CM_14`, `CM_15`, `CM_35`, `CM_36`, `CM_37`). Os **47 erros** concentraram-se exatamente nos **pares mínimos geométricos** esperados (detalhes em [`reports/metrics/error_analysis.csv`](reports/metrics/error_analysis.csv)):
- **`CM_28` → `CM_27` (17 erros, todos em `P_5c65aabd`):** ambos possuem indicador e médio estendidos com polegar aberto; a diferença é apenas a abertura em "V" (`CM_28`) vs. dedos unidos em "U" (`CM_27`), sensível à rotação lateral da mão na câmera.
- **`CM_64` → `CM_63` (12 erros) e `CM_64` → `CM_46` (4 erros):** mão aberta com dedos afastados (`CM_64`) confundida com dedos unidos (`CM_63`) ou semiflexionados em garra (`CM_46`).
- **`CM_46` → `CM_07` / `CM_64` (10 erros):** a curvatura dos dedos em garra (`CM_46`) varia de intensidade entre voluntários e sofre maior perda de profundidade em câmeras 2D.
- **Melhorias futuras:** aumentar o número de voluntários (maior diversidade de proporções manuais e ângulos), adicionar features explícitas de ângulos interdigitais e distâncias entre pontas dos dedos, e suavização temporal (janela deslizante) no serviço em tempo real.

---

## 3. Arquitetura do Repositório

```text
projeto_final_ESI/
├── collector_app/                 # Web App estático de coleta (MediaPipe no browser + Supabase)
├── configs/
│   └── params.yaml                # Hiperparâmetros e configurações centralizadas do pipeline
├── data/
│   ├── raw/                       # landmarks_raw.parquet (versionado via DVC no DagsHub)
│   ├── interim/                   # landmarks_clean.parquet (DVC)
│   └── processed/                 # train, val, train_val e test .parquet sem vazamento (DVC)
├── docs/
│   ├── architecture.md            # Visão dos 3 módulos de ESI
│   └── dataset_rationale.md       # Racional completo do recorte das 12 CMs, coleta e LGPD
├── models/
│   └── artifacts/                 # mlp_model.pt, preprocessor.joblib, label_encoder.joblib (DVC)
├── notebooks/
│   └── colab_train_pipeline.ipynb # Execução reprodutível de dvc repro em GPU (Google Colab)
├── reports/
│   ├── metrics/                   # JSONs/CSVs de split, auditoria, LOSO, treino, teste e erros
│   └── figures/                   # training_curves.png, confusion_matrix.png, per_class_f1.png
├── scripts/
│   └── start_service.py           # Entrypoint de produção (baixa modelo via DVC e sobe Uvicorn)
├── src/
│   ├── utils/                     # Leitura de configs e caminhos
│   ├── data_pipeline/             # Módulo 1 (ESI): collect, preprocess, audit, split
│   ├── model_pipeline/            # Módulo 2 (ESI + IA): augmentation, mlp, experiments, train, evaluate
│   └── service/                   # Módulo 3 (ESI): API FastAPI, schemas, demo_client e Web App
├── tests/                         # Testes automatizados (pytest)
├── Dockerfile                     # Container de produção (PyTorch CPU-only + FastAPI + DVC)
├── render.yaml                    # Blueprint de deploy gratuito no Render
├── dvc.yaml / dvc.lock            # DAG reprodutível do pipeline completo
└── pyproject.toml / poetry.lock   # Gestão de ambiente e dependências (Poetry)
```

---

## 4. Como Reproduzir Localmente

### 1. Instalar dependências (Poetry)
```powershell
poetry install
```

### 2. Baixar dataset e artefatos do modelo (DVC / DagsHub)
O remote padrão (`origin`) já está configurado em `.dvc/config`:
```powershell
poetry run dvc pull
```
*(Caso o repositório DagsHub exija autenticação local, configure em `.dvc/config.local`: `dvc remote modify origin --local user <usuario>` e `dvc remote modify origin --local password <token>`.)*

### 3. Reproduzir todo o pipeline de dados e modelos
```powershell
poetry run dvc repro
```
Estágios executados automaticamente conforme [`dvc.yaml`](dvc.yaml): `preprocess` → `split` → `experiments` → `train` → `evaluate`.

### 4. Executar o Serviço (API + Aplicação Web)
```powershell
poetry run uvicorn src.service.app:app --reload
```
- **Aplicação Web de Predição:** http://127.0.0.1:8000/
- **Swagger da API:** http://127.0.0.1:8000/docs
- **Cliente CLI de demonstração (OpenCV + MediaPipe → API):** `poetry run python -m src.service.demo_client`

### 5. Executar os testes automatizados
```powershell
poetry run pytest -v
```

---

## 5. Equipe

| Integrante | Contribuições Principais |
|---|---|
| *(Preencher nomes da equipe antes da entrega final)* | Coleta de dados, pipeline de dados, pipeline de modelos, API/deploy e documentação |
