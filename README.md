---
title: Libras CM Classifier
emoji: 🤟
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
---

# Classificação de Configurações de Mãos em Libras com Landmarks e MLP

Projeto unificado para as disciplinas de **Inteligência Artificial (IA)** e **Engenharia de Sistemas Inteligentes (ESI - CK0444)** — Universidade Federal do Ceará (UFC), Semestre 2026.2.

## Objetivo

Construir um sistema ponta a ponta para classificar configurações de mãos em **Libras** a partir de **landmarks** (21 pontos 3D extraídos da mão), utilizando uma rede neural **MLP**, unindo:

- **Foco de IA**: construção de dataset próprio (sem equivalente público), coleta ética (sem armazenamento de rostos/dados identificáveis — LGPD), divisão treino/validação/teste sem vazamento (agrupada por pessoa), modelagem com MLP e análise crítica de resultados e erros.
- **Foco de ESI**: arquitetura modular em três pipelines (**Dados**, **Modelos** e **Serviço via API**), versionamento de código (**Git**) e versionamento de dados, experimentos e artefatos (**DVC**).

## Estrutura do Projeto

```text
projeto_final_ESI/
├── Instruções/                # Enunciados oficiais de IA e ESI
├── configs/
│   └── params.yaml            # Parâmetros centralizados do pipeline e do modelo
├── data/
│   ├── raw/                   # Landmarks brutos coletados (versionado via DVC)
│   ├── interim/               # Dados limpos e normalizados (versionado via DVC)
│   └── processed/             # Splits treino/val/teste sem vazamento (versionado via DVC)
├── docs/
│   ├── architecture.md        # Arquitetura dos 3 módulos (ESI)
│   └── dataset_rationale.md   # Racional de coleta, recorte, rotulagem e LGPD (IA + ESI)
├── models/
│   └── artifacts/             # Binário do modelo campeão e pré-processadores (DVC)
├── notebooks/                 # EDA e análise crítica de erros
├── reports/
│   ├── metrics/               # Métricas em JSON (treino, validação, teste)
│   └── figures/               # Curvas de aprendizado e matriz de confusão
├── src/
│   ├── utils/                 # Utilitários compartilhados (configuração e paths)
│   ├── data_pipeline/         # Módulo 1 (ESI): coleta, pré-processamento e split
│   ├── model_pipeline/        # Módulo 2 (ESI + IA): experimentos, treino MLP e avaliação
│   └── service/               # Módulo 3 (ESI): API FastAPI e cliente de demonstração
├── tests/                     # Testes automatizados (pytest)
├── dvc.yaml                   # Pipeline reprodutível DVC
├── pyproject.toml             # Configuração do projeto e dependências (Poetry)
└── poetry.lock                # Lockfile de dependências reproduzíveis (gerado pelo Poetry)
```

## Configuração do Ambiente (Poetry)

```powershell
poetry install
```

## Autenticação no DVC Remote (DagsHub)

O remote padrão (`origin`) já está configurado em `.dvc/config`. Cada integrante deve configurar suas credenciais **localmente** (em `.dvc/config.local`, ignorado pelo Git):

```powershell
dvc remote modify origin --local user <seu-usuario-dagshub>
dvc remote modify origin --local password <seu-token-dagshub>
```

Para baixar os dados e modelos versionados:

```powershell
dvc pull
```

## Fluxo de Execução (Git + DVC + Poetry)

1. **Coleta de dados**: `poetry run python -m src.data_pipeline.collect`
2. **Versionar dados brutos no DVC**: `poetry run dvc add data/raw`
3. **Executar pipeline completo (pré-processamento -> split -> treino -> avaliação)**: `poetry run dvc repro`
4. **Subir o serviço de inferência (API)**: `poetry run uvicorn src.service.app:app --reload`
5. **Executar testes**: `poetry run pytest`
