-- Disposable PostgreSQL benchmark. Transaction rollback removes all fixtures.
-- No production connection; this is included only by the CI schema fixture.
create index if not exists fixture_chunks_fts_idx on public.document_chunks using gin(search_vector);
create index if not exists fixture_chunks_owner_idx on public.document_chunks(user_id);
create index if not exists fixture_chunks_document_idx on public.document_chunks(document_id);
begin;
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
declare item record; old_hit boolean; ranked_first integer; elapsed_old double precision; elapsed_new double precision; started timestamptz; trial integer; reference_ids integer[]; optimized_ids integer[]; reference_ms double precision;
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
      select array_agg(r.chunk_index order by r.ordinality) into optimized_ids
        from public.rank_document_chunks_v1(array[item.id],'battery calibration procedure') with ordinality r;
      if optimized_ids is distinct from reference_ids then raise exception 'ranked ordering changed: %',item.n; end if;
      raise notice 'ranking_comparison corpus=% trial=% reference_ms=% optimized_ms=%',item.n,trial,reference_ms,elapsed_new;
      if ranked_first is distinct from item.n-1 then raise exception 'late candidate missing: %',item.n; end if;
      if old_hit is distinct from (item.n=128) then raise exception 'unexpected baseline coverage: %',item.n; end if;
      raise notice 'retrieval_benchmark corpus=% trial=% old_hit=% ranked_first=% old_ms=% ranked_ms=%',item.n,trial,old_hit,ranked_first,elapsed_old,elapsed_new;
    end loop;
  end loop;
end $$;
explain (analyze,buffers) select * from public.rank_document_chunks_v1(array['00000000-0000-4000-8000-000000004096'::uuid],'battery calibration procedure');
reset role;
do $$ begin
 if has_function_privilege('anon','public.rank_document_chunks_v1(uuid[],text)','EXECUTE') then raise exception 'anon can execute retrieval'; end if;
 if has_function_privilege('service_role','public.rank_document_chunks_v1(uuid[],text)','EXECUTE') then raise exception 'service role can execute retrieval'; end if;
end $$;
rollback;
