# Racional do Dataset — Configurações de Mãos em Libras

Documento de apoio para a arguição de **ESI** e a apresentação de **IA**.

## 1. Problema e Originalidade do Dataset
- **Aplicação**: Classificação de configurações de mãos (CMs) em Libras utilizando coordenadas de landmarks (21 pontos 3D da mão) em uma rede MLP.
- **Verificação de inexistência de dataset público equivalente**: _(descrever buscas feitas no Kaggle, Hugging Face, UCI e justificativa do recorte próprio de CMs de Libras)_.

## 2. Protocolo de Coleta e Controles de Qualidade (Web App)
- **Equipamento / Extração**: Web App próprio (`collector_app/`) executando MediaPipe Hand Landmarker (1 mão, confiança mínima 50%) 100% no navegador do voluntário, com vídeo espelhado horizontalmente e envio automático para o Supabase.
- **Controles de qualidade aplicados durante a captura**:
  1. **Moldura central segura**: exige todos os 21 landmarks dentro da região central do quadro (margens de 10% horizontal e 8% vertical) e tamanho mínimo da palma (`scale2d >= 0.08`), evitando distorção de lente nas bordas e mãos muito distantes.
  2. **Mini-ciclos de "montar e desmontar" com giros suaves**: 5 rodadas de 5 amostras (= 25 amostras por classe, intervalo de 0,5s) com pausa de 2s entre rodadas instruindo o voluntário a relaxar a mão, refazer a CM e variar levemente a orientação do punho (~15° a 30°). Evita frames quase idênticos e reduz overfitting.
  3. **Guarda de profundidade no eixo $z$**: pausa automaticamente a captura quando $|z_9 - z_0| / \text{scale} > 0.65$, prevenindo giros extremos que ocultam dedos e introduzem ruído na componente $z$ estimada pelo MediaPipe (o que distorceria a normalização por `scale`).
- **Período de coleta**: _(preencher)_
- **Participantes e rotulagem**: _(quem coletou, como os rótulos foram atribuídos e validados)_
- **Classes selecionadas**: _(listar as CMs escolhidas e quantidade de amostras por classe; meta IA: >= 1.000 amostras totais)_.

## 3. Critérios de Recorte e Pré-processamento
- **Limpeza**: remoção de amostras inválidas/duplicadas e outliers extremos de `scale`.
- **Normalização puramente geométrica (sem `StandardScaler`)**:
  - Translação com o pulso (marco `0`) na origem.
  - Divisão pela distância euclidiana 3D entre o pulso (marco `0`) e a base do dedo médio (marco `9`):
    $$\text{scale} = \sqrt{(x_9 - x_0)^2 + (y_9 - y_0)^2 + (z_9 - z_0)^2}$$
  - Não se aplica `StandardScaler` para não deformar a topologia real da mão ao equalizar variâncias de micro e macromovimentos.
- **Data Augmentation geométrico (apenas no treino)**: espelhamento horizontal e pequenas rotações/cisalhamento 3D no espaço de landmarks.

## 4. Divisão dos Dados (Prevenção de Vazamento)
- **Estratégia**: validação cruzada **Leave-One-Subject-Out (LOSO)** agrupada por `person_id` no tuning de hiperparâmetros e conjunto de teste totalmente independente (voluntários separados, sem augmentation).

## 5. Ética e Privacidade (LGPD)
- Nenhuma imagem de rosto ou dado pessoal identificável é salvo ou transmitido — o MediaPipe roda no navegador do voluntário e apenas vetores numéricos de landmarks com identificadores anônimos (`person_id`) são enviados ao Supabase (com RLS restringindo a chave pública apenas a `INSERT`).
- Todos os voluntários aceitam termo de consentimento livre e esclarecido antes da coleta.
