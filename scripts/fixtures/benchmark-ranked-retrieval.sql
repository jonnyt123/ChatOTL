-- Disposable PostgreSQL benchmark. Transaction rollback removes all fixtures.
-- No production connection; this is included only by the CI schema fixture.
create index if not exists fixture_chunks_fts_idx on public.document_chunks using gin(search_vector);
create index if not exists fixture_chunks_owner_idx on public.document_chunks(user_id);
create index if not exists fixture_chunks_document_idx on public.document_chunks(document_id);
begin;
-- Experimental disposable-only per-document top-K: any row outside its
-- document's top ten cannot belong to the global top ten under the same ordering.
create function public.fixture_rank_lateral(p_document_ids uuid[],p_question text)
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
revoke all on function public.fixture_rank_lateral(uuid[],text) from public,anon,service_role;
grant execute on function public.fixture_rank_lateral(uuid[],text) to authenticated;

insert into public.documents(id,user_id,name,status)
select id,'11111111-1111-4111-8111-111111111111',name,'ready'
from (values ('00000000-0000-4000-8000-000000000128'::uuid,'manual-small'),
 ('00000000-0000-4000-8000-000000001024'::uuid,'manual-medium'),
 ('00000000-0000-4000-8000-000000004096'::uuid,'manual-large')) as sizes(id,name);
insert into public.document_chunks(document_id,user_id,chunk_index,content)
select id,'11111111-1111-4111-8111-111111111111',i,
case when i=n-1 then repeat('battery calibration procedure ',8)
 when i%4=0 then 'battery calibration procedure general archive ' || repeat('background ',20)
 else 'unrelated workspace export reference ' || repeat('background ',20) end
from (values ('00000000-0000-4000-8000-000000000128'::uuid,128),
 ('00000000-0000-4000-8000-000000001024'::uuid,1024),
 ('00000000-0000-4000-8000-000000004096'::uuid,4096)) as sizes(id,n)
cross join lateral generate_series(0,n-1) i;
analyze public.document_chunks;
set local role authenticated;
select set_config('request.jwt.claim.sub','11111111-1111-4111-8111-111111111111',true);
do $$
declare item record; old_hit boolean; ranked_first integer; elapsed_old double precision; elapsed_new double precision; started timestamptz; trial integer; reference_ids integer[]; ranked_ids integer[]; reference_ms double precision;
begin
  for item in select * from (values ('00000000-0000-4000-8000-000000000128'::uuid,128),
 ('00000000-0000-4000-8000-000000001024'::uuid,1024),
 ('00000000-0000-4000-8000-000000004096'::uuid,4096)) as sizes(id,n) loop
    for trial in 1..5 loop
      started := clock_timestamp();
      select exists(select 1 from (select chunk_index from public.document_chunks
        where document_id=item.id and user_id=auth.uid()
          and search_vector @@ websearch_to_tsquery('english','battery calibration procedure')
        order by chunk_index,document_id limit 48) candidate where chunk_index=item.n-1) into old_hit;
      elapsed_old := extract(epoch from clock_timestamp()-started)*1000;
      started := clock_timestamp();
      select array_agg(r.chunk_index order by r.score desc,r.chunk_index) into reference_ids
      from (select c.chunk_index, ts_rank_cd(c.search_vector,websearch_to_tsquery('english','battery calibration procedure')) as score
        from public.document_chunks c join public.documents d on d.id=c.document_id and d.user_id=c.user_id
        where c.user_id=(select auth.uid()) and d.status='ready' and c.document_id=item.id
        and c.search_vector @@ websearch_to_tsquery('english','battery calibration procedure')
        order by score desc,c.chunk_index limit 10) r;
      reference_ms := extract(epoch from clock_timestamp()-started)*1000;
      started := clock_timestamp();
      select chunk_index into ranked_first from public.rank_document_chunks_v1(array[item.id],'battery calibration procedure') limit 1;
      elapsed_new := extract(epoch from clock_timestamp()-started)*1000;
      select array_agg(r.chunk_index order by r.ordinality) into ranked_ids
        from public.rank_document_chunks_v1(array[item.id],'battery calibration procedure') with ordinality r;
      if ranked_ids is distinct from reference_ids then raise exception 'ranked ordering changed: %',item.n; end if;
      raise notice 'ranking_comparison corpus=% trial=% reference_ms=% ranked_ms=%',item.n,trial,reference_ms,elapsed_new;
      if ranked_first is distinct from item.n-1 then raise exception 'late candidate missing: %',item.n; end if;
      if old_hit is distinct from (item.n=128) then raise exception 'unexpected baseline coverage: %',item.n; end if;
      raise notice 'retrieval_benchmark corpus=% trial=% old_hit=% ranked_first=% old_ms=% ranked_ms=%',item.n,trial,old_hit,ranked_first,elapsed_old,elapsed_new;
    end loop;
  end loop;
end $$;
explain (analyze,buffers) select * from public.rank_document_chunks_v1(array['00000000-0000-4000-8000-000000004096'::uuid],'battery calibration procedure');
do $$
declare ids uuid[]; question text; ref text[]; alternative text[]; t0 timestamptz; reference_ms double precision; alternative_ms double precision; trial integer;
begin
  foreach ids slice 1 in array array[
    array['00000000-0000-4000-8000-000000004096'::uuid,'00000000-0000-4000-8000-000000004096'::uuid,'00000000-0000-4000-8000-000000004096'::uuid],
    array['00000000-0000-4000-8000-000000004096'::uuid,'00000000-0000-4000-8000-000000001024'::uuid,'00000000-0000-4000-8000-000000000128'::uuid],
    array['00000000-0000-4000-8000-000000000128'::uuid,'00000000-0000-4000-8000-000000004096'::uuid,'00000000-0000-4000-8000-000000001024'::uuid]
  ] loop
    foreach question in array array['battery calibration procedure','workspace export reference','"battery calibration"','the and','-battery','nonexistent marker'] loop
      for trial in 1..3 loop
        t0:=clock_timestamp();
        select array_agg(r.document_id::text||':'||r.chunk_index::text order by r.ordinality) into ref from public.rank_document_chunks_v1(ids,question) with ordinality r;
        reference_ms:=extract(epoch from clock_timestamp()-t0)*1000;
        t0:=clock_timestamp();
        select array_agg(r.document_id::text||':'||r.chunk_index::text order by r.ordinality) into alternative from public.fixture_rank_lateral(ids,question) with ordinality r;
        alternative_ms:=extract(epoch from clock_timestamp()-t0)*1000;
        if alternative is distinct from ref then raise exception 'per-document ranking changed result: % %',ids,question; end if;
        raise notice 'lateral_comparison first=% query=% trial=% reference_ms=% candidate_ms=% hits=%',ids[1],question,trial,reference_ms,alternative_ms,coalesce(cardinality(ref),0);
      end loop;
    end loop;
  end loop;
end $$;

reset role;
do $$ begin
 if has_function_privilege('anon','public.rank_document_chunks_v1(uuid[],text)','EXECUTE') then raise exception 'anon can execute retrieval'; end if;
 if has_function_privilege('service_role','public.rank_document_chunks_v1(uuid[],text)','EXECUTE') then raise exception 'service role can execute retrieval'; end if;
end $$;

-- Additional independent fixture: eight production-sized documents, a foreign
-- owner, a failed registration and inconsistent chunk ownership.
reset role;
insert into public.documents(id,user_id,name,status)
select ('10000000-0000-4000-8000-'||lpad(i::text,12,'0'))::uuid,
 case when i=9 then '22222222-2222-4222-8222-222222222222'::uuid else '11111111-1111-4111-8111-111111111111'::uuid end,
 'benchmark-'||i,case when i=10 then 'failed' else 'ready' end
from generate_series(1,10) i;
insert into public.document_chunks(document_id,user_id,chunk_index,content)
select d.id,case when i=8 and j=299 then '22222222-2222-4222-8222-222222222222'::uuid else d.user_id end,j,
 case when i=9 or i=10 or (i=8 and j=299) then repeat('foreign restricted invoice ',20)
 when j=299 then repeat('exact invoice reconciliation ',8)
 when j%11=0 then 'invoice reconciliation for archive '||repeat('finance ',110)
 when j%7=0 then 'camera focus aperture lens documentation '||repeat('optical ',40)
 when j%3=0 then 'workspace recovery and draft retention '||repeat('project ',25)
 else 'ordinary entry '||i||' '||j||' '||repeat('background ',12) end
from generate_series(1,10) i
join public.documents d on d.id=('10000000-0000-4000-8000-'||lpad(i::text,12,'0'))::uuid
cross join generate_series(0,299) j;
analyze public.documents;
analyze public.document_chunks;
set local role authenticated;
select set_config('request.jwt.claim.sub','11111111-1111-4111-8111-111111111111',true);
do $qualify$
declare ids uuid[]; owned uuid[]; mixed uuid[]; foreign_id uuid:='10000000-0000-4000-8000-000000000009';
 failed_id uuid:='10000000-0000-4000-8000-000000000010';
 item record; q text; a jsonb; b jsonb; t0 timestamptz; ra double precision; rb double precision; trial integer;
begin
 select array_agg(('10000000-0000-4000-8000-'||lpad(i::text,12,'0'))::uuid order by i) into owned from generate_series(1,8) i;
 mixed:=owned[1:6]||array[foreign_id,failed_id];
 for item in select * from (values ('one',owned[1:1]),('eight',owned),('mixed',mixed),
 ('reordered',array[owned[8],owned[1],owned[3],owned[2],owned[5],owned[6],owned[7],owned[4]]),
 ('duplicates',array[owned[1],owned[1],owned[2]])) as cases(label,doc_ids) loop
  ids:=item.doc_ids;
  foreach q in array array['invoice reconciliation','workspace recovery','"camera focus"','invoice OR aperture','invoice -archive','exact invoice reconciliation','foreign restricted','no_such_marker_123','the and','-invoice',repeat('invoice ',100)||'aperture'] loop
   for trial in 1..4 loop
    -- Compare complete returned rows, including content, in their original order.
    if trial%2=1 then
     t0:=clock_timestamp();
     select jsonb_agg(to_jsonb(r)-'ordinality' order by r.ordinality) into a from public.rank_document_chunks_v1(ids,q) with ordinality r;
     ra:=extract(epoch from clock_timestamp()-t0)*1000;
     t0:=clock_timestamp();
     select jsonb_agg(to_jsonb(r)-'ordinality' order by r.ordinality) into b from public.fixture_rank_lateral(ids,q) with ordinality r;
     rb:=extract(epoch from clock_timestamp()-t0)*1000;
    else
     t0:=clock_timestamp();
     select jsonb_agg(to_jsonb(r)-'ordinality' order by r.ordinality) into b from public.fixture_rank_lateral(ids,q) with ordinality r;
     rb:=extract(epoch from clock_timestamp()-t0)*1000;
     t0:=clock_timestamp();
     select jsonb_agg(to_jsonb(r)-'ordinality' order by r.ordinality) into a from public.rank_document_chunks_v1(ids,q) with ordinality r;
     ra:=extract(epoch from clock_timestamp()-t0)*1000;
    end if;
    if a is distinct from b then raise exception 'qualification mismatch: % %',item.label,q; end if;
    if coalesce(jsonb_array_length(b),0)>10 then raise exception 'excerpt limit exceeded'; end if;
    if exists(select from jsonb_array_elements(coalesce(b,'[]'::jsonb)) j where (j->>'document_id')::uuid in (foreign_id,failed_id) or j->>'content' like '%foreign restricted%') then raise exception 'owner/status isolation failed'; end if;
    raise notice 'alternating_rank workload=% query=% trial=% reference_ms=% candidate_ms=% hits=%',item.label,array_position(array['invoice reconciliation','workspace recovery','"camera focus"','invoice OR aperture','invoice -archive','exact invoice reconciliation','foreign restricted','no_such_marker_123','the and','-invoice',repeat('invoice ',100)||'aperture'],q),trial,ra,rb,coalesce(jsonb_array_length(b),0);
   end loop;
  end loop;
 end loop;
 if exists(select from public.fixture_rank_lateral(owned||array[foreign_id],'invoice')) or exists(select from public.fixture_rank_lateral(array[]::uuid[],'invoice')) or exists(select from public.fixture_rank_lateral(array[foreign_id],'invoice')) then raise exception 'candidate input or ownership guard failed'; end if;
 perform set_config('request.jwt.claim.sub','22222222-2222-4222-8222-222222222222',true);
 if exists(select from public.fixture_rank_lateral(owned,'invoice')) then raise exception 'other user can read owner files'; end if;
 if (select count(*) from public.fixture_rank_lateral(array[foreign_id],'foreign restricted'))<>10 then raise exception 'foreign owner cannot access own files'; end if;
end;
$qualify$;
reset role;
do $qualify$
begin
 if has_function_privilege('anon','public.fixture_rank_lateral(uuid[],text)','execute') or has_function_privilege('service_role','public.fixture_rank_lateral(uuid[],text)','execute') then raise exception 'candidate unauthorized grant'; end if;
end;
$qualify$;


-- Qualify the exact CLI-generated replacement and its rollback in this
-- disposable transaction. The original ranking has already been compared.
\if :{?ranked_optimization}
\i :ranked_optimization
do $migration_check$
begin
 if (select prosrc from pg_proc where oid='public.rank_document_chunks_v1(uuid[],text)'::regprocedure)
    is distinct from (select prosrc from pg_proc where oid='public.fixture_rank_lateral(uuid[],text)'::regprocedure)
 then raise exception 'generated migration differs from measured candidate'; end if;
 if (select prosecdef or provolatile<>'s' from pg_proc where oid='public.rank_document_chunks_v1(uuid[],text)'::regprocedure) or
    not has_function_privilege('authenticated','public.rank_document_chunks_v1(uuid[],text)','execute') or
    has_function_privilege('anon','public.rank_document_chunks_v1(uuid[],text)','execute') or
    has_function_privilege('service_role','public.rank_document_chunks_v1(uuid[],text)','execute') then raise exception 'migration permission regression'; end if;
end $migration_check$;
set local role authenticated;
select set_config('request.jwt.claim.sub','11111111-1111-4111-8111-111111111111',true);
do $migration_check$
declare doc uuid:='10000000-0000-4000-8000-000000000001'; foreign_doc uuid:='10000000-0000-4000-8000-000000000009';
begin
 if (select count(*) from public.rank_document_chunks_v1(array[doc,foreign_doc],'invoice reconciliation'))<>10 then raise exception 'migrated ranked retrieval failed'; end if;
 if exists(select from public.rank_document_chunks_v1(array[foreign_doc],'foreign restricted')) then raise exception 'migrated owner guard failed'; end if;
end $migration_check$;
reset role;
-- Restore the original function, not a destructive drop.
\ir ../../supabase/migrations/20261209104417_rank_document_chunks_v1.sql
do $migration_check$
begin
 if (select prosrc from pg_proc where oid='public.rank_document_chunks_v1(uuid[],text)'::regprocedure)
    is not distinct from (select prosrc from pg_proc where oid='public.fixture_rank_lateral(uuid[],text)'::regprocedure) then raise exception 'rollback did not restore original ranking'; end if;
end $migration_check$;
set local role authenticated;
select set_config('request.jwt.claim.sub','11111111-1111-4111-8111-111111111111',true);
do $migration_check$
begin
 if (select count(*) from public.rank_document_chunks_v1(array['10000000-0000-4000-8000-000000000001'::uuid],'invoice reconciliation'))<>10 then raise exception 'rollback retrieval failed'; end if;
end $migration_check$;
reset role;
\echo Ranked optimization migration and rollback verified.
\endif

rollback;
do $qualify$ begin if to_regprocedure('public.fixture_rank_lateral(uuid[],text)') is not null then raise exception 'candidate rollback failed'; end if; end $qualify$;
