# Arquitetura do Sistema (ESI + IA)

O sistema é dividido nos três módulos exigidos pela disciplina de **Engenharia de Sistemas Inteligentes**, versionados com **Git** (código) e **DVC** (dados, pipeline e artefatos de modelo):

1. **Módulo de Pipeline de Dados (`src/data_pipeline/`)**
   - `collect.py`: coleta de landmarks da mão com metadados anonimizados.
   - `preprocess.py`: limpeza, validação e normalização relativa ao punho e à escala.
   - `split.py`: divisão estratificada/agrupada por pessoa (`person_id`) para treino, validação e teste.

2. **Módulo de Pipeline de Modelos (`src/model_pipeline/`)**
   - `experiments.py`: comparação de arquiteturas/hiperparâmetros candidatos (MLP e baselines).
   - `train.py`: treinamento do modelo MLP campeão e exportação do binário + artefatos de pré-processamento.
   - `evaluate.py`: avaliação no conjunto de teste com geração de métricas (acurácia, F1) e matriz de confusão.

3. **Módulo de Serviço (`src/service/`)**
   - `app.py` e `schemas.py`: API REST em FastAPI que carrega o binário do modelo campeão e expõe o endpoint de predição.
   - `demo_client.py`: demonstração prática enviando landmarks em tempo real para a API.
