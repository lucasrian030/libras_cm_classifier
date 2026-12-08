# Racional do Dataset — Configurações de Mãos em Libras

Documento de apoio para a arguição de **ESI** e a apresentação de **IA**.

## 1. Problema e Originalidade do Dataset
- **Aplicação**: Classificação de **12 Configurações de Mãos (CMs) não-alfabéticas em Libras** utilizando coordenadas de landmarks (21 pontos 3D da mão) em uma rede MLP.
- **Referência linguística**: [*Ferraz, 2019*](https://clubedelibras.ufc.br/wp-content/uploads/2023/03/dic-maos-libras.pdf)
- **Verificação de inexistência de dataset público equivalente**: Datasets públicos disponíveis no Kaggle/GitHub/UCI concentram-se no alfabeto manual (datilologia A–Z, sobretudo ASL ou subconjuntos estáticos do alfabeto em Libras). Nosso recorte **exclui deliberadamente CMs puramente alfabéticas e numéricas**, focando em CMs fonológicas produtivas de Libras que não possuem base pública equivalente em landmarks 3D.

## 2. Racional do Recorte das 12 Classes (ESI + IA)
Critérios objetivos adotados para selecionar as 12 CMs:
1. **Exclusão de datilologia/numerais puros** (originalidade do dataset — requisito IA).
2. **Alta produtividade lexical** no dicionário de [*Ferraz, 2019*](https://clubedelibras.ufc.br/wp-content/uploads/2023/03/dic-maos-libras.pdf).
3. **Presença de pares mínimos geométricos** para enriquecer a matriz de confusão e a análise crítica de erros:
   - `CM_14` vs. `CM_15` vs. `CM_18` (extensão/flexão do indicador e destaque do polegar);
   - `CM_27` vs. `CM_28` (indicador e médio unidos vs. afastados em "V", com polegar destacado);
   - `CM_36` vs. `CM_37` (polegar aberto vs. fechado com indicador e mínimo estendidos);
   - `CM_46` vs. `CM_63` vs. `CM_64` (mão aberta em garra vs. dedos unidos vs. dedos abertos).
4. **Baixa auto-oclusão severa** na webcam e escopo contido (12 classes × 25 amostras = 300 amostras/voluntário em ~3–4 min), viabilizando coleta com múltiplos voluntários (validação LOSO) e superando com folga o mínimo de 1.000 amostras.

| ID | CM (Ferraz, 2019) | Descrição | Exemplos de sinais em Libras |
|---|---|---|---|
| `CM_07` | CM 7 (p. 58) | Mão fechada com polegar destacado | Ônibus, Mulher, Melhor, Mochila |
| `CM_14` | CM 14 (p. 102) | Mão fechada com indicador destacado | Perguntar, Porque, Dúvida, Proibir |
| `CM_15` | CM 15 (p. 112) | Mão fechada com indicador projetado e dobrado | Computador, Difícil, Médico, Dente |
| `CM_18` | CM 18 (p. 129) | Mão fechada com indicador dobrado e polegar destacado | Palavra, Local, Assistir, Inglês |
| `CM_27` | CM 27 (p. 170) | "U" com polegar destacado | Cavalo, Coelho, Tranquil@, Coisa |
| `CM_28` | CM 28 (p. 175) | "V" com polegar destacado | Fortaleza, Particular, Chinelo |
| `CM_35` | CM 35 (p. 209) | Mão aberta com dedo médio dobrado | Fácil, Saúde, Contato, Amanhã |
| `CM_36` | CM 36 (p. 216) | Indicador, mínimo e polegar destacados | INES, Atrair |
| `CM_37` | CM 37 (p. 218) | Indicador e mínimo destacados (polegar fechado) | Documento, Banheiro, Cama |
| `CM_46` | CM 46/47 (p. 264) | Dedos dobrados e entreabertos (garra) | Querer, Árvore, Mundo, Festa |
| `CM_63` | CM 63 (p. 341) | Mão aberta com dedos unidos e polegar destacado | Casa, Conversar, Amig@, Agora |
| `CM_64` | CM 64 (p. 350) | Mão aberta com dedos abertos | Calor, Nascer, Desanimad@ |

## 3. Protocolo de Coleta e Controles de Qualidade (Web App)
- **Equipamento / Extração**: Web App próprio (`collector_app/`) executando MediaPipe Hand Landmarker (1 mão, confiança mínima 50%) 100% no navegador do voluntário, com vídeo espelhado horizontalmente e envio automático para o Supabase.
- **Controles de qualidade aplicados durante a captura**:
  1. **Moldura central segura**: exige todos os 21 landmarks dentro da região central do quadro (margens de 10% horizontal e 8% vertical) e tamanho mínimo da palma (`scale2d >= 0.08`), evitando distorção de lente nas bordas e mãos muito distantes.
  2. **Mini-ciclos de "montar e desmontar" com giros suaves**: 5 rodadas de 5 amostras (= 25 amostras por classe, intervalo de 0,5s) com pausa de 2s entre rodadas instruindo o voluntário a relaxar a mão, refazer a CM e variar levemente a orientação do punho (~15° a 30°). Evita frames quase idênticos e reduz overfitting.
  3. **Guarda de profundidade no eixo $z$**: pausa automaticamente a captura quando $|z_9 - z_0| / \text{scale} > 0.65$, prevenindo giros extremos que ocultam dedos e introduzem ruído na componente $z$ estimada pelo MediaPipe (o que distorceria a normalização por `scale`).
- **Participantes e rotulagem**: 9 voluntários distintos identificados apenas por `person_id` anônimo; a rotulagem é atribuída automaticamente pela etapa guiada no coletor web (`collector_app/`) com imagem de referência, descrição e dica de execução para cada CM, e auditada posteriormente via `src/data_pipeline/audit.py`.
- **Classes selecionadas e volume**: 12 CMs não-alfabéticas × 225 amostras por classe = **2.700 amostras válidas** (0,00% de descarte no pré-processamento), superando com folga o mínimo de 1.000 amostras exigido em IA.

## 4. Critérios de Recorte e Pré-processamento
- **Limpeza**: remoção de amostras inválidas/duplicadas e outliers extremos de `scale`, além de auditoria de consistência geométrica (`src/data_pipeline/audit.py`).
- **Normalização puramente geométrica (sem `StandardScaler`)**:
  - Correção da razão de aspecto (`aspect_ratio`) da webcam em `x` e `z`.
  - Translação com o pulso (marco `0`) na origem.
  - Canonização de lateralidade (mão esquerda espelhada em `x -> -x` para alinhar à mão direita).
  - Divisão pela distância euclidiana 3D entre o pulso (marco `0`) e a base do dedo médio (marco `9`):
    $$\text{scale} = \sqrt{(x_9 - x_0)^2 + (y_9 - y_0)^2 + (z_9 - z_0)^2}$$
  - Não se aplica `StandardScaler` para não deformar a topologia real da mão ao equalizar variâncias de micro e macromovimentos.
- **Data Augmentation geométrico (avaliado apenas no treino)**: espelhamento horizontal e pequenas rotações/cisalhamento 3D no espaço de landmarks (`src/model_pipeline/augmentation.py`).

## 5. Divisão dos Dados (Prevenção de Vazamento)
Divisão agrupada estritamente por `person_id` (`src/data_pipeline/split.py`), isolando primeiro **2 voluntários inéditos** para o conjunto de teste independente (600 amostras). Sobre os **7 voluntários restantes** (2.100 amostras de desenvolvimento), aplica-se validação cruzada **Leave-One-Subject-Out (LOSO, 7 folds)** na seleção de hiperparâmetros e, em seguida, uma divisão fixa de **6 voluntários para treino** (1.800 amostras) e **1 voluntário para validação** (300 amostras) no treinamento do modelo final com *early stopping*.

## 6. Ética e Privacidade (LGPD)
- Nenhuma imagem de rosto ou dado pessoal identificável é salvo ou transmitido — o MediaPipe roda no navegador do voluntário e apenas vetores numéricos de landmarks com identificadores anônimos (`person_id`) são enviados ao Supabase (com RLS restringindo a chave pública apenas a `INSERT`).
- Todos os voluntários aceitam termo de consentimento livre e esclarecido antes da coleta.
