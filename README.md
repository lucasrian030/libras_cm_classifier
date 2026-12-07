# Classificação de Configurações de Mãos em Libras com Landmarks 3D e MLP

Sistema ponta a ponta para reconhecimento em tempo real de **12 Configurações de Mãos (CMs) não-alfabéticas em Libras** a partir de **21 landmarks 3D da mão** (MediaPipe) e uma rede neural **MLP** (PyTorch), desenvolvido na Universidade Federal do Ceará (UFC — Semestre 2026.2).

---

## Documentação Específica por Disciplina

Este repositório unifica o projeto das duas disciplinas. Escolha o guia correspondente para acessar rapidamente os requisitos, métricas, links e equipe de cada cadeira:

- **[Guia de Avaliação — Engenharia de Sistemas Inteligentes (ESI — CK0444)](docs/guia_esi.md)**  
  *Foco:* arquitetura dos 3 módulos (Pipeline de Dados, Pipeline de Modelos e Módulo de Serviço), racional de recorte, Git + DVC/DagsHub, Poetry, testes automatizados, API FastAPI, Docker e deploy em nuvem.
- **[Guia de Avaliação — Inteligência Artificial (IA)](docs/guia_ia.md)**  
  *Foco:* originalidade do dataset próprio, coleta ética (LGPD), pré-processamento geométrico, divisão sem vazamento (LOSO + teste inédito), arquitetura MLP, curvas, matriz de confusão e análise crítica de erros.

---

## Links Rápidos (Aplicações no Ar e Artefatos)

| Recurso | Link |
|---|---|
| **Aplicação Web de Predição ao Vivo (API + Webcam)** | https://libras-cm-classifier.onrender.com/ |
| **Documentação Interativa da API (Swagger / OpenAPI)** | https://libras-cm-classifier.onrender.com/docs |
| **Health Check da API** | https://libras-cm-classifier.onrender.com/health |
| **Aplicação Web de Coleta de Dados (GitHub Pages)** | https://lucasrian030.github.io/libras_cm_classifier/ |
| **Repositório de Código (GitHub)** | https://github.com/lucasrian030/libras_cm_classifier |
| **Dataset Bruto em CSV (Google Drive)** | https://drive.google.com/file/d/1ENJ04IklOtzSxO4XZwAi090SxDVsMLdJ/view?usp=sharing |
| **Versionamento de Dados e Modelos (DVC / DagsHub)** | https://dagshub.com/lucasrian030/libras_cm_classifier |

> **Nota (Render Free Tier):** o servidor hiberna após 15 minutos de inatividade e leva ~30–50 segundos para acordar na primeira requisição.

---

## Visão Geral e Resultados Principais

- **Dataset próprio (LGPD):** **2.700 amostras válidas** (225/classe, 0% descarte) coletadas de **9 voluntários distintos** via coletor web com MediaPipe rodando 100% no navegador (sem armazenar imagens ou rostos).
- **Split sem vazamento (`person_id`):** 7 voluntários em desenvolvimento (2.100 amostras — usados em **LOSO 7 folds** para seleção de hiperparâmetros e depois em **6 treino / 1 validação** para o treino final com *early stopping*) e **2 voluntários inéditos** isolados para teste (600 amostras).
- **Modelo campeão:** `HandshapeMLP [128, 64]`, `BatchNorm1d`, `ReLU`, `dropout = 0.30`, `AdamW` (`lr = 1e-3`), **63 features geométricas sem PCA**.

| Avaliação | Acurácia | F1-Score Macro | Detalhes |
|---|---:|---:|---|
| **Validação Cruzada LOSO (7 folds)** | 88,76% | 88,53% ± 9,73% | 24 configs em [`experiments_loso.csv`](reports/metrics/experiments_loso.csv) |
| **Teste Independente (2 voluntários inéditos)** | **92,17%** | **91,95%** | 47 erros / 600 em [`test_metrics.json`](reports/metrics/test_metrics.json) |

![Matriz de Confusão no Conjunto de Teste](reports/figures/confusion_matrix.png)

---

## Estrutura do Repositório

```text
projeto_final_ESI/
├── collector_app/                 # Web App estático de coleta (MediaPipe no browser + Supabase)
├── configs/
│   └── params.yaml                # Parâmetros centralizados do pipeline e do modelo
├── data/                          # raw/, interim/, processed/ (versionados via DVC no DagsHub)
├── docs/
│   ├── guia_esi.md                # Guia completo para o professor de ESI (CK0444)
│   ├── guia_ia.md                 # Guia completo para o professor de IA
│   ├── architecture.md            # Arquitetura detalhada dos 3 módulos
│   └── dataset_rationale.md       # Racional das 12 CMs, controles de qualidade e LGPD
├── models/
│   └── artifacts/                 # mlp_model.pt, preprocessor.joblib, label_encoder.joblib (DVC)
├── notebooks/
│   └── colab_train_pipeline.ipynb # Reprodução completa em GPU (Google Colab)
├── reports/
│   ├── metrics/                   # Métricas (split, auditoria, LOSO, treino, teste, erros)
│   └── figures/                   # Curvas de treino, matriz de confusão e F1 por classe
├── scripts/
│   └── start_service.py           # Entrypoint de produção (baixa binários via DVC e sobe API)
├── src/
│   ├── utils/                     # Configuração e caminhos
│   ├── data_pipeline/             # Módulo 1: collect, preprocess, audit, split
│   ├── model_pipeline/            # Módulo 2: augmentation, mlp, experiments, train, evaluate
│   └── service/                   # Módulo 3: FastAPI, schemas, demo_client e Web App
├── tests/                         # Testes automatizados (pytest)
├── Dockerfile / render.yaml       # Containerização e deploy no Render
├── dvc.yaml / dvc.lock            # Pipeline reprodutível DVC
└── pyproject.toml / poetry.lock   # Ambiente e dependências (Poetry)
```

---

## Como Reproduzir Localmente

```powershell
# 1. Instalar dependências
poetry install

# 2. Autenticar no DVC Remote (DagsHub — qualquer conta DagsHub funciona, pois o repo é público)
poetry run dvc remote modify origin --local user <seu-usuario-dagshub>
poetry run dvc remote modify origin --local password <seu-token-dagshub>

# 3. Baixar dataset e binários do modelo já treinado (DVC / DagsHub)
poetry run dvc pull

# 4. Subir a API + Aplicação Web localmente (http://127.0.0.1:8000) — já usa o modelo baixado!
poetry run uvicorn src.service.app:app --reload

# 5. (Opcional) Reproduzir todo o pipeline do zero (preprocess -> split -> experiments -> train -> evaluate)
poetry run dvc repro

# 6. Executar testes automatizados
poetry run pytest -v
```
