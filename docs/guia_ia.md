# Guia de Avaliação — Inteligência Artificial (IA)

Documento dedicado à disciplina de **Inteligência Artificial** — *Do problema ao modelo, com dados próprios* (UFC, 2026.2).

---

## Equipe (IA)

| Integrante | Contribuições Principais |
|---|---|
| **Lucas Rian de Sousa Pereira** | Coleta de dados, pipeline de pré-processamento e modelagem MLP, API/demo e documentação |
| **Naiely da Silva Pinto** | Coleta e validação do dataset, racional das 12 CMs, análise de resultados e apresentação |
| **Kayo Moreira Vasconcelos** | Coleta de dados, apoio na análise de experimentos/erros e apresentação |
| **Adilio Juvencio de Freitas** | Coleta de dados, apoio na avaliação do modelo e apresentação |

---

## 1. Problema, Relevância e Originalidade do Dataset

- **Aplicação:** classificação multiclasse de **12 Configurações de Mãos (CMs) não-alfabéticas em Libras** a partir de 21 landmarks 3D da mão extraídos via *MediaPipe*.
- **Relevância:** apoia ferramentas educacionais de ensino de Libras, jogos interativos e sistemas de acessibilidade, indo além do alfabeto manual.
- **Inexistência de dataset público equivalente:** bases públicas no Kaggle, UCI e Hugging Face focam quase exclusivamente na datilologia estática (alfabeto A–Z, sobretudo ASL). Nosso recorte seleciona **12 CMs fonológicas não-alfabéticas** baseadas em *Ferraz (2019)* / *Felipe & Monteiro (2001)*, incluindo **pares mínimos geométricos** intencionais (`CM_14`/`CM_15`/`CM_18`, `CM_27`/`CM_28`, `CM_36`/`CM_37`, `CM_46`/`CM_63`/`CM_64`).
- **Métricas de sucesso:** **F1-Score Macro** (métrica principal de otimização) e **Acurácia**.
- **Documentação completa do recorte:** [`docs/dataset_rationale.md`](dataset_rationale.md).

---

## 2. Construção do Dataset, Pré-processamento e Ética (LGPD)

- **Coleta e rotulagem guiada:** aplicação web própria ([`collector_app/`](../collector_app/), no ar em https://lucasrian030.github.io/libras_cm_classifier/) executando *MediaPipe Hand Landmarker* no navegador. Cada voluntário realiza 5 rodadas × 5 amostras por classe (25 amostras/CM), com pausa entre rodadas para remontar a mão e variar levemente o ângulo.
- **Volume e balanceamento:** **2.700 amostras válidas** coletadas de **9 voluntários distintos** (**225 amostras por classe**, 0,00% de descarte — bem acima do mínimo sugerido de 1.000 amostras).
- **Ética e privacidade (LGPD):** nenhuma imagem, vídeo ou rosto é armazenado ou enviado pela rede. Apenas vetores numéricos de landmarks e um `person_id` aleatório anônimo são persistidos mediante consentimento livre e esclarecido.
- **Pré-processamento puramente geométrico ([`src/data_pipeline/preprocess.py`](../src/data_pipeline/preprocess.py)):**
  1. Correção de razão de aspecto (`aspect_ratio`) da câmera;
  2. Translação do pulso (marco `0`) para a origem `(0, 0, 0)`;
  3. Canonização de lateralidade (mão esquerda espelhada em `x -> -x`);
  4. Normalização de escala pela distância euclidiana 3D entre o pulso (marco `0`) e a base do dedo médio (marco `9`).
  - *Sem `StandardScaler`:* preservamos a geometria 3D real da mão sem distorcer variâncias de micro e macromovimentos.
- **Divisão sem vazamento ([`src/data_pipeline/split.py`](../src/data_pipeline/split.py)):**
  - **Desenvolvimento (`train_val`, 7 voluntários / 2.100 amostras):** usado em **LOSO (7 folds)** para seleção de hiperparâmetros e, em seguida, dividido em **6 voluntários de treino (1.800)** + **1 voluntário de validação (300)** para o treino final com *early stopping*.
  - **Teste independente (`test`, 2 voluntários inéditos / 600 amostras):** `P_117f6c97` e `P_5c65aabd`, isolados do início ao fim.

---

## 3. Modelo MLP e Código

- **Arquitetura escolhida:** Rede **MLP** em PyTorch (`HandshapeMLP` em [`src/model_pipeline/mlp.py`](../src/model_pipeline/mlp.py)), adequada para vetores geométricos de 63 features com inferência em tempo real.
- **Experimentos (24 configurações em LOSO — 7 folds):** [`src/model_pipeline/experiments.py`](../src/model_pipeline/experiments.py) e tabela completa em [`reports/metrics/experiments_loso.csv`](../reports/metrics/experiments_loso.csv).
- **Hiperparâmetros campeões:**
  - Camadas ocultas: `[128, 64]` + `BatchNorm1d` + `ReLU`
  - `Dropout = 0.30`, `AdamW` (`lr = 0.001`, `weight_decay = 1e-4`), `ReduceLROnPlateau` e *Early Stopping*
  - **Sem PCA** (todas as 63 features geométricas superaram PCA 95% e 99%) e `augmentation_copies = 0`
  - **LOSO F1 Macro médio (7 folds):** **88,53% ± 9,73%** (Acurácia: 88,76%)
- **Treinamento e reprodução em GPU:** [`src/model_pipeline/train.py`](../src/model_pipeline/train.py) e [`notebooks/colab_train_pipeline.ipynb`](../notebooks/colab_train_pipeline.ipynb).

---

## 4. Resultados no Teste e Análise Crítica de Erros

Métricas completas em [`reports/metrics/test_metrics.json`](../reports/metrics/test_metrics.json) (600 amostras, 2 voluntários inéditos):

| Métrica | Valor |
|---|---:|
| **Acurácia** | **92,17%** (553 / 600) |
| **F1-Score Macro** | **91,95%** |
| **Precisão Macro** | **92,89%** |
| **Recall Macro** | **92,17%** |
| Voluntário `P_117f6c97` (300 amostras) | Acurácia 93,33% \| F1 Macro 92,49% |
| Voluntário `P_5c65aabd` (300 amostras) | Acurácia 91,00% \| F1 Macro 90,02% |

### Curvas de Treinamento, Matriz de Confusão e F1 por Classe

![Curvas de Treinamento](../reports/figures/training_curves.png)

![Matriz de Confusão](../reports/figures/confusion_matrix.png)

![F1-Score por Classe](../reports/figures/per_class_f1.png)

### Análise dos 47 Erros ([`reports/metrics/error_analysis.csv`](../reports/metrics/error_analysis.csv))
Cinco classes atingiram **F1 = 100%** no teste (`CM_14`, `CM_15`, `CM_35`, `CM_36`, `CM_37`). Os erros concentraram-se nos **pares mínimos geométricos**:
- **`CM_28` → `CM_27` (17 erros, todos em `P_5c65aabd`):** diferença sutil entre indicador/médio afastados em "V" (`CM_28`) e unidos em "U" (`CM_27`), sensível à rotação lateral da mão.
- **`CM_64` → `CM_63` (12 erros) e `CM_64` → `CM_46` (4 erros):** dedos abertos (`CM_64`) confundidos com dedos unidos (`CM_63`) ou curvados em garra (`CM_46`).
- **`CM_46` → `CM_07` / `CM_64` (10 erros):** variação individual no grau de curvatura da garra e menor precisão da estimativa de profundidade `z` em câmeras 2D.

### Limitações e Trabalhos Futuros
- Expandir a base para mais voluntários, aumentando a diversidade anatômica e de ângulos.
- Adicionar features explícitas de ângulos interdigitais e distâncias entre pontas dos dedos.
- Aplicar suavização temporal (janela deslizante) para estabilizar predições em vídeo contínuo.

---

## 5. Acesso ao Código, Dataset e Demonstração

- **Código-fonte (GitHub):** https://github.com/lucasrian030/libras_cm_classifier
- **Dataset em CSV (Google Drive — acesso direto):** https://drive.google.com/file/d/1ENJ04IklOtzSxO4XZwAi090SxDVsMLdJ/view?usp=sharing
- **Dataset e modelos versionados (DVC / DagsHub):** https://dagshub.com/lucasrian030/libras_cm_classifier
- **Aplicação Web ao Vivo:** https://libras-cm-classifier.onrender.com/
