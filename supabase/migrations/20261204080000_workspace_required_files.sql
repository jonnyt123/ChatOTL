alter table public.project_workspaces
  add column required_files text[] not null default '{}'
    check (cardinality(required_files) <= 24 and array_position(required_files, null) is null);

create function public.create_project_workspace_with_files(
  p_user_id uuid, p_title text, p_goal text, p_completion_criteria text, p_web_search_enabled boolean,
  p_required_files text[]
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
    set required_files = p_required_files where w.id = v_workspace_id returning w.*;
end;
$$;

revoke all on function public.create_project_workspace_with_files(uuid, text, text, text, boolean, text[])
  from public, anon, authenticated;
grant execute on function public.create_project_workspace_with_files(uuid, text, text, text, boolean, text[])
  to service_role;

create or replace function public.enqueue_project_workspace_run(p_workspace_id uuid, p_user_id uuid, p_use_search boolean)
returns setof public.project_workspace_runs
language plpgsql
security invoker
set search_path = ''
as $$
declare
  v_workspace public.project_workspaces;
  v_plan text;
begin
  perform pg_catalog.pg_advisory_xact_lock(pg_catalog.hashtextextended(p_user_id::text, 43017));
  select * into v_workspace from public.project_workspaces where id = p_workspace_id and user_id = p_user_id;
  if not found then raise exception 'Workspace not found.' using errcode = 'P0002'; end if;

  select plan into v_plan from public.subscriptions
  where user_id = p_user_id and plan in ('pro', 'unlimited') and status in ('active', 'trialing');
  if not found then raise exception 'A paid plan is required.' using errcode = '42501'; end if;
  if p_use_search and not v_workspace.web_search_enabled then
    raise exception 'Enable Web Search for this workspace first.' using errcode = '22023';
  end if;
  if (select count(*) from public.project_workspace_runs
      where user_id = p_user_id and created_at >= now() - interval '24 hours') >=
      (case when v_plan = 'unlimited' then 3 else 2 end) then
    raise exception 'Daily workspace run limit reached.' using errcode = 'P0001';
  end if;

  return query insert into public.project_workspace_runs
    (workspace_id, user_id, plan, brief, use_web_search, max_steps)
  values (p_workspace_id, p_user_id, v_plan,
    jsonb_build_object('title', v_workspace.title, 'goal', v_workspace.goal,
      'criteria', v_workspace.completion_criteria, 'requiredFiles', v_workspace.required_files),
    p_use_search, case when v_plan = 'unlimited' then 5 else 3 end)
  returning *;
end;
$$;
