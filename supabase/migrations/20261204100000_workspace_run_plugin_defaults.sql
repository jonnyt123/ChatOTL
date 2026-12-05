alter table public.project_workspaces
  add column run_web_search_default boolean not null default false,
  add column run_files_default boolean not null default false,
  add constraint project_workspace_run_search_requires_connection
    check (not run_web_search_default or web_search_enabled);

create function public.create_project_workspace_with_run_defaults(
  p_user_id uuid, p_title text, p_goal text, p_completion_criteria text, p_web_search_enabled boolean,
  p_required_files text[], p_run_web_search_default boolean, p_run_files_default boolean
)
returns setof public.project_workspaces
language plpgsql
security invoker
set search_path = ''
as $$
declare
  v_workspace_id uuid;
begin
  select w.id into strict v_workspace_id from public.create_project_workspace(
    p_user_id, p_title, p_goal, p_completion_criteria, p_web_search_enabled
  ) w;
  return query update public.project_workspaces w
    set required_files = p_required_files,
        run_web_search_default = p_run_web_search_default,
        run_files_default = p_run_files_default
    where w.id = v_workspace_id returning w.*;
end;
$$;

create function public.project_workspace_run_file_ids(p_workspace_id uuid, p_user_id uuid)
returns uuid[]
language sql
stable
security invoker
set search_path = ''
as $$
  select array(
    select d.id
    from public.project_workspaces w
    join public.conversation_documents l on l.conversation_id = w.conversation_id and l.user_id = w.user_id
    join public.documents d on d.id = l.document_id and d.user_id = w.user_id and d.status = 'ready'
    where w.id = p_workspace_id and w.user_id = p_user_id
    order by l.created_at desc, d.id
    limit 4
  );
$$;

revoke all on function public.create_project_workspace_with_run_defaults(uuid, text, text, text, boolean, text[], boolean, boolean)
  from public, anon, authenticated;
grant execute on function public.create_project_workspace_with_run_defaults(uuid, text, text, text, boolean, text[], boolean, boolean)
  to service_role;
revoke all on function public.project_workspace_run_file_ids(uuid, uuid) from public, anon, authenticated;
grant execute on function public.project_workspace_run_file_ids(uuid, uuid) to service_role;

create or replace function public.queue_project_workspace_run(
  p_workspace_id uuid, p_user_id uuid, p_use_search boolean, p_use_files boolean,
  p_parent_run_id uuid default null, p_feedback text default ''
)
returns setof public.project_workspace_runs
language plpgsql
security invoker
set search_path = ''
as $$
declare
  v_documents uuid[] := '{}';
  v_run_id uuid;
begin
  perform 1 from public.project_workspaces where id = p_workspace_id and user_id = p_user_id;
  if not found then raise exception 'Workspace not found.' using errcode = 'P0002'; end if;

  if p_use_files then
    v_documents := public.project_workspace_run_file_ids(p_workspace_id, p_user_id);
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
