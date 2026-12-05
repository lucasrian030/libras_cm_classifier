# Imagem Docker otimizada para deploy em nuvem (Render Free Tier / Docker)
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    PORT=7860

# Usuario nao-root exigido pelo Hugging Face Spaces (UID 1000)
RUN useradd -m -u 1000 user
WORKDIR /home/user/app

# Dependencias de sistema minimas para git/dvc
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*

# Instala dependencias enxutas de producao (PyTorch CPU-only + FastAPI + DVC)
COPY --chown=user requirements-service.txt .
RUN pip install --no-cache-dir -r requirements-service.txt

# Copia apenas o necessario para servir a API, a Web Demo e puxar artefatos via DVC
COPY --chown=user configs/ ./configs/
COPY --chown=user src/ ./src/
COPY --chown=user scripts/ ./scripts/
COPY --chown=user collector_app/classes.json ./collector_app/classes.json
COPY --chown=user collector_app/images/ ./collector_app/images/
COPY --chown=user .dvc/config ./.dvc/config
COPY --chown=user .dvcignore ./.dvcignore
COPY --chown=user dvc.yaml ./dvc.yaml
COPY --chown=user dvc.lock ./dvc.lock

# Cria diretorio de artefatos e inicializa git minimo para o DVC operar sem avisos
RUN mkdir -p models/artifacts && chown -R user:user /home/user/app

USER user
RUN git init -q
EXPOSE 7860

CMD ["python", "scripts/start_service.py"]
