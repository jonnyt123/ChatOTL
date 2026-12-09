-- Replace ranking plan without changing RPC signature, permissions, ownership or result ordering.
create or replace function public.rank_document_chunks_v1(p_document_ids uuid[],p_question text)
returns table(document_id uuid,chunk_index integer,content text)
language sql stable security invoker set search_path=''
as $$
  with q as materialized (select pg_catalog.websearch_to_tsquery('english'::pg_catalog.regconfig,pg_catalog.left(p_question,700)) as terms)
  select d.id,r.chunk_index,r.content
  from public.documents d cross join q
  cross join lateral (
    select c.chunk_index,c.content,pg_catalog.ts_rank_cd(c.search_vector,q.terms) as score
    from public.document_chunks c
    where c.document_id=d.id and c.user_id=d.user_id and c.search_vector @@ q.terms
    order by score desc,c.chunk_index limit 10
  ) r
  where d.user_id=(select auth.uid()) and d.status='ready'
    and d.id=any(p_document_ids) and pg_catalog.cardinality(p_document_ids) between 1 and 8
    and pg_catalog.numnode(q.terms)>0 and pg_catalog.querytree(q.terms)<>'T'
  order by r.score desc,pg_catalog.array_position(p_document_ids,d.id),r.chunk_index limit 10;
$$;
revoke all on function public.rank_document_chunks_v1(uuid[],text) from public,anon,service_role;
grant execute on function public.rank_document_chunks_v1(uuid[],text) to authenticated;
