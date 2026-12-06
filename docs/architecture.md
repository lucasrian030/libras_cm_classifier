# Arquitetura do Sistema (ESI + IA)

O sistema é dividido nos três módulos exigidos pela disciplina de **Engenharia de Sistemas Inteligentes**, versionados com **Git** (código) e **DVC** (dados, pipeline e artefatos de modelo):

1. **Módulo de Pipeline de Dados (`src/data_pipeline/` + `collector_app/`)**
   - `collector_app/`: aplicação web estática (GitHub Pages) que executa o MediaPipe 100% no navegador do voluntário (LGPD) e envia landmarks anonimizados ao Supabase.
   - `collect.py`: sincronização dos dados do Supabase (ou coleta local via webcam) para `data/raw/landmarks_raw.parquet`.
   - `preprocess.py`: correção de razão de aspecto, canonização de lateralidade, normalização relativa ao punho e à escala 3D (sem `StandardScaler`).
   - `audit.py`: auditoria de outliers geométricos e possíveis ruídos de rotulagem.
   - `split.py`: divisão agrupada estritamente por pessoa (`person_id`) para treino, validação e teste sem vazamento.

2. **Módulo de Pipeline de Modelos (`src/model_pipeline/`)**
   - `mlp.py` e `augmentation.py`: arquitetura PyTorch `HandshapeMLP`, carregamento de artefatos e data augmentation geométrico 3D.
   - `experiments.py`: busca de hiperparâmetros com 24 configurações candidatas em validação cruzada LOSO (7 folds).
   - `train.py`: treinamento do modelo MLP campeão e exportação dos binários (`mlp_model.pt`, `preprocessor.joblib`, `label_encoder.joblib`).
   - `evaluate.py`: avaliação no conjunto de teste independente com geração de métricas (acurácia, F1 Macro), matriz de confusão, F1 por classe e análise detalhada de erros.

3. **Módulo de Serviço (`src/service/`)**
   - `app.py` e `schemas.py`: API REST em FastAPI (`/health`, `/model-info`, `POST /predict`, `/docs`) que encapsula o binário do modelo campeão.
   - `static/`: aplicação web de predição em tempo real com webcam + MediaPipe + galeria das 12 configurações, servida pela própria API em produção (Docker no Render).
   - `demo_client.py`: cliente CLI alternativo em OpenCV + MediaPipe consumindo a API localmente.
