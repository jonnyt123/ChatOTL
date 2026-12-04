alter table public.project_workspace_runs
  add column source_document_ids uuid[] not null default '{}' check (cardinality(source_document_ids) <= 4);

create function public.queue_project_workspace_run(
  p_workspace_id uuid, p_user_id uuid, p_use_search boolean, p_use_files boolean,
  p_parent_run_id uuid default null, p_feedback text default ''
)
returns setof public.project_workspace_runs
language plpgsql
security invoker
set search_path = ''
as $$
declare
  v_conversation_id uuid;
  v_documents uuid[] := '{}';
  v_run_id uuid;
begin
  select conversation_id into v_conversation_id from public.project_workspaces
    where id = p_workspace_id and user_id = p_user_id;
  if not found then raise exception 'Workspace not found.' using errcode = 'P0002'; end if;

  if p_use_files then
    v_documents := array(
      select d.id from public.conversation_documents l join public.documents d on d.id = l.document_id
      where l.conversation_id = v_conversation_id and l.user_id = p_user_id
        and d.user_id = p_user_id and d.status = 'ready'
      order by l.created_at desc, d.id limit 4
    );
    if cardinality(v_documents) = 0 then
      raise exception 'No usable project files.' using errcode = '22023';
    end if;
  end if;

  if p_parent_run_id is null then
    select r.id into strict v_run_id from public.enqueue_project_workspace_run(p_workspace_id, p_user_id, p_use_search) r;
  else
    select r.id into strict v_run_id from public.continue_project_workspace_run(
      p_workspace_id, p_user_id, p_parent_run_id, p_feedback, p_use_search) r;
  end if;
  return query update public.project_workspace_runs r
    set source_document_ids = v_documents where r.id = v_run_id returning r.*;
end;
$$;

create function public.load_project_workspace_file_excerpts(p_run_id uuid, p_lease_id uuid)
returns table (document_name text, chunk_index integer, excerpt text)
language sql
stable
security invoker
set search_path = ''
as $$
  select left(d.name, 255), c.chunk_index, left(c.content, 1500)
  from public.project_workspace_runs r
  join public.project_workspaces w on w.id = r.workspace_id and w.user_id = r.user_id
  join public.conversation_documents l on l.conversation_id = w.conversation_id and l.user_id = r.user_id
  join public.documents d on d.id = l.document_id and d.user_id = r.user_id and d.status = 'ready'
  cross join lateral (
    select dc.chunk_index, dc.content from public.document_chunks dc
    where dc.document_id = d.id and dc.user_id = r.user_id
    order by dc.chunk_index limit 2
  ) c
  where r.id = p_run_id and r.state = 'running' and r.lease_id = p_lease_id
    and r.lease_until > now() and d.id = any(r.source_document_ids)
  order by d.name, d.id, c.chunk_index
  limit 8;
$$;

revoke all on function public.queue_project_workspace_run(uuid, uuid, boolean, boolean, uuid, text)
  from public, anon, authenticated;
revoke all on function public.load_project_workspace_file_excerpts(uuid, uuid)
  from public, anon, authenticated;
grant execute on function public.queue_project_workspace_run(uuid, uuid, boolean, boolean, uuid, text) to service_role;
grant execute on function public.load_project_workspace_file_excerpts(uuid, uuid) to service_role;
