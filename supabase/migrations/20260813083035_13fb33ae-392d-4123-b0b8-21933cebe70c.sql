-- Move knowledge-base vectors to the new (non-OpenAI) embedding model: 3072 dims.
alter table public.knowledge_chunks
  add column if not exists embedding_v2 extensions.vector(3072),
  add column if not exists metadata jsonb not null default '{}'::jsonb;

-- Legacy vectors stay in place (their text is reused for re-indexing) but new
-- rows only need the new column.
alter table public.knowledge_chunks alter column embedding drop not null;

grant update on public.knowledge_chunks to authenticated;

create index if not exists knowledge_chunks_embedding_v2_idx
  on public.knowledge_chunks using hnsw ((embedding_v2::extensions.halfvec(3072)) extensions.halfvec_cosine_ops);

create or replace function public.match_kb_chunks_v2(
  query_embedding extensions.vector(3072),
  _kb_id uuid,
  _match_count integer default 5
)
returns table (
  id uuid,
  document_id uuid,
  content text,
  metadata jsonb,
  similarity float
)
language sql stable
security invoker
set search_path = public, extensions
as $$
  select
    c.id,
    c.document_id,
    c.content,
    c.metadata,
    1 - (c.embedding_v2::extensions.halfvec(3072) <=> query_embedding::extensions.halfvec(3072)) as similarity
  from public.knowledge_chunks c
  where c.kb_id = _kb_id
    and c.embedding_v2 is not null
  order by c.embedding_v2::extensions.halfvec(3072) <=> query_embedding::extensions.halfvec(3072)
  limit _match_count;
$$;

revoke all on function public.match_kb_chunks_v2(extensions.vector(3072), uuid, integer) from public;
grant execute on function public.match_kb_chunks_v2(extensions.vector(3072), uuid, integer) to authenticated;
grant execute on function public.match_kb_chunks_v2(extensions.vector(3072), uuid, integer) to service_role;

-- Flag documents whose vectors came from the old provider so the UI can offer a re-index.
update public.knowledge_documents d
set status = 'error',
    error_message = 'Re-index required: the embedding provider changed. Click Re-index to rebuild this document.'
where exists (
  select 1 from public.knowledge_chunks c
  where c.document_id = d.id and c.embedding_v2 is null
);