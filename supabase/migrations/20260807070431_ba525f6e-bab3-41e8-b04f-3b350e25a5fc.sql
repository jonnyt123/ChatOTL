create schema if not exists extensions;

-- Drop the helper that depends on the vector type before moving the extension
-- (the function signature is re-qualified after the move)
drop function if exists public.match_kb_chunks(vector(1536), uuid, integer);

-- Move pgvector to the extensions schema
alter extension vector set schema extensions;

-- Recreate the helper with the relocated vector type
-- Search path includes extensions so the vector operators resolve
create or replace function public.match_kb_chunks(
  query_embedding extensions.vector(1536),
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
security invoker
set search_path = public, extensions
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

grant execute on function public.match_kb_chunks(extensions.vector(1536), uuid, integer) to authenticated;
grant execute on function public.match_kb_chunks(extensions.vector(1536), uuid, integer) to service_role;

-- ai_request_events is only written by the service-role-backed rate-limit function
-- and has no user-facing policies or authenticated grants, so RLS is not needed.
alter table public.ai_request_events disable row level security;