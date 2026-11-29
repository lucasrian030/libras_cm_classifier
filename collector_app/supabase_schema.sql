-- Schema do banco de dados no Supabase para coleta anonima de landmarks em Libras
-- Execute este script no SQL Editor do seu projeto Supabase.

create table if not exists public.landmark_samples (
    id bigint generated always as identity primary key,
    created_at timestamptz not null default now(),
    person_id text not null,
    session_id text not null,
    label text not null,
    hand_side text,
    detection_confidence real,
    aspect_ratio real,
    landmarks jsonb not null,
    device_type text,
    consent_accepted boolean not null default true,
    constraint landmarks_must_be_array check (jsonb_typeof(landmarks) = 'array' and jsonb_array_length(landmarks) = 21)
);

-- Indices para facilitar consultas por voluntario (LOSO) e por classe
create index if not exists idx_landmark_samples_person_id on public.landmark_samples (person_id);
create index if not exists idx_landmark_samples_label on public.landmark_samples (label);
create index if not exists idx_landmark_samples_session_id on public.landmark_samples (session_id);

-- Permissoes explicitas de schema, tabela e sequence
grant usage on schema public to anon, service_role;
grant insert on table public.landmark_samples to anon;
grant usage, select on all sequences in schema public to anon;
grant select, insert, update, delete on table public.landmark_samples to service_role;

-- Ativa Row Level Security (RLS):
-- O Web App (chave anon) SO pode INSERIR novas amostras.
-- Ninguem consegue ler, alterar ou apagar amostras de outros voluntarios pela chave publica.
alter table public.landmark_samples enable row level security;

drop policy if exists "Permitir insercao anonima de landmarks" on public.landmark_samples;
create policy "Permitir insercao anonima de landmarks"
    on public.landmark_samples
    for insert
    to anon
    with check (consent_accepted = true);
