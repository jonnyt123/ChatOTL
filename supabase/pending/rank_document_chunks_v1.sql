-- Staged migration: qualify against disposable PostgreSQL before generating
-- the production migration with the repository's Supabase CLI.
create or replace function public.rank_document_chunks_v1(
  p_document_ids uuid[], p_question text
) returns table(document_id uuid, chunk_index integer, content text)
language sql stable security invoker set search_path = ''
as $$
  with query as (
    select pg_catalog.websearch_to_tsquery('english'::pg_catalog.regconfig, pg_catalog.left(p_question, 700)) as terms
  )
  select c.document_id, c.chunk_index, c.content
  from public.document_chunks c
  join public.documents d on d.id = c.document_id and d.user_id = c.user_id
  cross join query q
  where (select auth.uid()) = c.user_id
    and d.status = 'ready'
    and pg_catalog.cardinality(p_document_ids) between 1 and 8
    and c.document_id = any(p_document_ids)
    and pg_catalog.numnode(q.terms) > 0
    and pg_catalog.querytree(q.terms) <> 'T'
    and c.search_vector @@ q.terms
  order by pg_catalog.ts_rank_cd(c.search_vector, q.terms) desc,
    pg_catalog.array_position(p_document_ids, c.document_id), c.chunk_index
  limit 10;
$$;
revoke all on function public.rank_document_chunks_v1(uuid[], text) from public, anon, service_role;
grant execute on function public.rank_document_chunks_v1(uuid[], text) to authenticated;
