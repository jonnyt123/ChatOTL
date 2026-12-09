-- Read-only aggregate report, manually executed by an authorized database operator.
-- Candidates are not deletion decisions: upload registration may still be recovering.
-- Counts include all registration statuses, without filenames, owner IDs or content.
with candidates as (
  select o.created_at, o.updated_at, exists(select 1 from public.documents d where d.storage_path=o.name) as registered
  from storage.objects o where o.bucket_id='chatotl-files'
), missing as (
  select d.status,d.created_at,d.updated_at from public.documents d
  where not exists(select 1 from storage.objects o where o.bucket_id='chatotl-files' and o.name=d.storage_path)
)
select (select count(*) from candidates) as storage_objects,
  (select count(*) from candidates where registered) as registered_objects,
  (select count(*) from candidates where not registered and created_at < now()-interval '24 hours' and updated_at < now()-interval '24 hours') as older_unregistered_candidates,
  (select count(*) from candidates where not registered and not (coalesce(created_at < now()-interval '24 hours',false) and coalesce(updated_at < now()-interval '24 hours',false))) as recent_or_unknown_unregistered_candidates,
  (select count(*) from missing where status='ready' and created_at < now()-interval '24 hours' and updated_at < now()-interval '24 hours') as older_ready_missing_objects,
  (select count(*) from missing where status in ('processing','failed')) as incomplete_missing_objects;
