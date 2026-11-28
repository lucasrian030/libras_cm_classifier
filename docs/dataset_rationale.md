# Racional do Dataset — Configurações de Mãos em Libras

Documento de apoio para a arguição de **ESI** e a apresentação de **IA**.

## 1. Problema e Originalidade do Dataset
- **Aplicação**: Classificação de configurações de mãos em Libras utilizando coordenadas de landmarks (21 pontos 3D da mão).
- **Verificação de inexistência de dataset público equivalente**: _(descrever buscas feitas no Kaggle, Hugging Face, UCI e justificativa do recorte próprio)_.

## 2. Protocolo de Coleta e Rotulagem
- **Equipamento / Extração**: Webcam + MediaPipe Hands (apenas coordenadas de landmarks).
- **Período de coleta**: _(preencher)_
- **Participantes e rotulagem**: _(quem coletou, como os rótulos foram atribuídos e validados)_
- **Classes selecionadas**: _(listar as configurações de mãos escolhidas e quantidade de amostras por classe; meta IA: >= 1.000 amostras totais)_.

## 3. Critérios de Recorte e Pré-processamento
- **Limpeza**: remoção de frames sem detecção confiável ou duplicados.
- **Normalização**: translação relativa ao punho (landmark 0) e normalização de escala para invariância a posição e distância da câmera.

## 4. Divisão dos Dados (Prevenção de Vazamento)
- **Estratégia**: divisão agrupada por `person_id` (treino / validação / teste), garantindo que amostras da mesma pessoa não vazem entre os conjuntos.

## 5. Ética e Privacidade (LGPD)
- Nenhuma imagem de rosto ou dado pessoal identificável é armazenado no dataset — apenas vetores numéricos de landmarks com identificadores anônimos (`person_id`).
- Todos os voluntários participaram com consentimento livre e esclarecido.
