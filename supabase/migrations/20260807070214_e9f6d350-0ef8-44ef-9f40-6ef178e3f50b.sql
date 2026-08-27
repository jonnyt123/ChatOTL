create extension if not exists vector;

create type public.kb_document_source as enum ('file', 'url', 'text');

create type public.kb_document_status as enum ('pending', 'indexing', 'ready', 'error');

create table public.knowledge_bases (
  id uuid primary key default gen_random_uuid(),
  user_id uuid not null references auth.users(id) on delete cascade,
  title text not null,
  description text,
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);

grant select, insert, update, delete on public.knowledge_bases to authenticated;
grant all on public.knowledge_bases to service_role;

alter table public.knowledge_bases enable row level security;

create policy "Users can manage their own knowledge bases"
  on public.knowledge_bases for all
  to authenticated
  using (auth.uid() = user_id)
  with check (auth.uid() = user_id);

create table public.knowledge_documents (
  id uuid primary key default gen_random_uuid(),
  kb_id uuid not null references public.knowledge_bases(id) on delete cascade,
  user_id uuid not null references auth.users(id) on delete cascade,
  title text not null,
  source_type public.kb_document_source not null,
  storage_path text,
  source_url text,
  content_preview text,
  status public.kb_document_status not null default 'pending',
  chunk_count integer not null default 0,
  error_message text,
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);

grant select, insert, update, delete on public.knowledge_documents to authenticated;
grant all on public.knowledge_documents to service_role;

alter table public.knowledge_documents enable row level security;

create policy "Users can manage documents in their own knowledge bases"
  on public.knowledge_documents for all
  to authenticated
  using (auth.uid() = user_id)
  with check (auth.uid() = user_id);

create table public.knowledge_chunks (
  id uuid primary key default gen_random_uuid(),
  document_id uuid not null references public.knowledge_documents(id) on delete cascade,
  kb_id uuid not null references public.knowledge_bases(id) on delete cascade,
  user_id uuid not null references auth.users(id) on delete cascade,
  content text not null,
  embedding vector(1536) not null,
  index integer not null default 0,
  embedding_model text not null default 'text-embedding-3-small',
  created_at timestamptz not null default now()
);

grant select, insert, delete on public.knowledge_chunks to authenticated;
grant all on public.knowledge_chunks to service_role;

alter table public.knowledge_chunks enable row level security;

create policy "Users can manage chunks in their own knowledge bases"
  on public.knowledge_chunks for all
  to authenticated
  using (auth.uid() = user_id)
  with check (auth.uid() = user_id);

create index knowledge_documents_kb_id_idx on public.knowledge_documents (kb_id);
create index knowledge_chunks_kb_id_idx on public.knowledge_chunks (kb_id);
create index knowledge_chunks_document_id_idx on public.knowledge_chunks (document_id);
create index knowledge_chunks_embedding_idx on public.knowledge_chunks using hnsw (embedding vector_cosine_ops);

alter table public.conversations
  add column if not exists knowledge_base_id uuid references public.knowledge_bases(id) on delete set null;

create or replace function public.match_kb_chunks(
  query_embedding vector(1536),
  _kb_id uuid,
  _match_count integer default 5
)
returns table (
  id uuid,
  document_id uuid,
  content text,
  similarity float
)
language sql stable
set search_path = public
as $$
  select
    c.id,
    c.document_id,
    c.content,
    1 - (c.embedding <=> query_embedding) as similarity
  from public.knowledge_chunks c
  where c.kb_id = _kb_id
  order by c.embedding <=> query_embedding
  limit _match_count;
$$;

grant execute on function public.match_kb_chunks(vector(1536), uuid, integer) to authenticated;
grant execute on function public.match_kb_chunks(vector(1536), uuid, integer) to service_role;

-- Storage policies for the new knowledge-docs bucket
create policy "Users can upload their own knowledge documents"
  on storage.objects for insert
  to authenticated
  with check (bucket_id = 'knowledge-docs' and (storage.foldername(name))[1] = auth.uid()::text);

create policy "Users can read their own knowledge documents"
  on storage.objects for select
  to authenticated
  using (bucket_id = 'knowledge-docs' and (storage.foldername(name))[1] = auth.uid()::text);

create policy "Users can delete their own knowledge documents"
  on storage.objects for delete
  to authenticated
  using (bucket_id = 'knowledge-docs' and (storage.foldername(name))[1] = auth.uid()::text);

-- Updated-at triggers
create trigger knowledge_bases_updated_at
  before update on public.knowledge_bases
  for each row execute function public.set_updated_at();

create trigger knowledge_documents_updated_at
  before update on public.knowledge_documents
  for each row execute function public.set_updated_at();