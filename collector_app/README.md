# Web App de Coleta — Configurações de Mãos em Libras

Aplicação web estática (sem necessidade de build) que executa o **MediaPipe Hand Landmarker** 100% no navegador do voluntário, garantindo privacidade (LGPD — nenhuma imagem ou vídeo sai do dispositivo) e enviando apenas os 21 landmarks 3D para o **Supabase**.

## 1. Configurar o Supabase

1. Crie um projeto gratuito em [supabase.com](https://supabase.com).
2. No menu **SQL Editor**, cole e execute o conteúdo de `supabase_schema.sql`.
3. Em **Project Settings -> API**, copie:
   - `Project URL` e `anon public` key -> cole em `collector_app/config.js`.
   - `Project URL` e `service_role` key -> cole no arquivo `.env` na raiz do projeto (use `.env.example` como modelo; nunca faça commit do `.env`).

## 2. Personalizar as Configurações de Mãos (CMs)

Edite `collector_app/classes.json` com a lista definitiva de CMs escolhidas pelo grupo e adicione as respectivas imagens de referência em `collector_app/images/`.

## 3. Testar localmente

```powershell
python -m http.server 5500 --directory collector_app
```

Acesse `http://localhost:5500` no navegador.

## 4. Publicar de graça (para enviar o link aos voluntários)

- **GitHub Pages**: nas configurações do repositório (`Settings -> Pages`), publique via GitHub Actions ou apontando para a pasta `collector_app/` (ou importe o repositório na **Vercel** definindo *Root Directory* = `collector_app`).

## 5. Trazer os dados para o pipeline DVC

```powershell
poetry run python -m src.data_pipeline.collect --sync
poetry run dvc add data/raw/landmarks_raw.parquet
git add data/raw/landmarks_raw.parquet.dvc
git commit -m "data: atualiza coleta de landmarks"
poetry run dvc push
```
