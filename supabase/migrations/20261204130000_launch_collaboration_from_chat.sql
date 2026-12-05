alter table public.project_workspaces add column chat_launch_id uuid;
create unique index project_workspaces_chat_launch_idx
  on public.project_workspaces (user_id, chat_launch_id) where chat_launch_id is not null;

create function public.launch_collaborative_workspace(
  p_user_id uuid, p_launch_id uuid, p_title text, p_goal text, p_criteria text
)
returns setof public.project_workspaces
language plpgsql
security invoker
set search_path = ''
as $$
declare
  v_workspace public.project_workspaces;
begin
  if p_launch_id is null then
    raise exception 'A launch identifier is required.' using errcode = '22023';
  end if;

  -- The existing queue uses the same per-owner lock for its daily limit.
  perform pg_catalog.pg_advisory_xact_lock(pg_catalog.hashtextextended(p_user_id::text, 43017));

  select * into v_workspace from public.project_workspaces w
    where w.user_id = p_user_id and w.chat_launch_id = p_launch_id;
  if found then
    if not exists (
      select 1 from public.project_workspace_runs r
      where r.workspace_id = v_workspace.id and r.user_id = p_user_id and r.parent_run_id is null
        and r.brief ->> 'goal' = p_goal
    ) then
      raise exception 'This launch identifier has a different brief.' using errcode = '22023';
    end if;
    return next v_workspace;
    return;
  end if;

  select * into strict v_workspace from public.create_project_workspace(
    p_user_id, p_title, p_goal, p_criteria, false
  );
  perform public.queue_collaborative_workspace_run(
    v_workspace.id, p_user_id, false, false, null, '', null
  );

  return query update public.project_workspaces w
    set chat_launch_id = p_launch_id where w.id = v_workspace.id returning w.*;
end;
$$;

revoke all on function public.launch_collaborative_workspace(uuid, uuid, text, text, text)
  from public, anon, authenticated;
grant execute on function public.launch_collaborative_workspace(uuid, uuid, text, text, text) to service_role;
