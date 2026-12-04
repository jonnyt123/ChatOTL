alter table public.project_workspace_runs
  add column parent_step integer check (parent_step is null or parent_step > 0);

create function public.queue_project_workspace_run_from_step(
  p_workspace_id uuid, p_user_id uuid, p_use_search boolean, p_use_files boolean,
  p_parent_run_id uuid, p_feedback text, p_parent_step integer
)
returns setof public.project_workspace_runs
language plpgsql
security invoker
set search_path = ''
as $$
declare
  v_checkpoint jsonb;
  v_run_id uuid;
begin
  if p_parent_step is null or p_parent_step < 1 then
    raise exception 'Invalid saved step.' using errcode = '22023';
  end if;

  select r.steps -> (p_parent_step - 1) into v_checkpoint
  from public.project_workspace_runs r
  where r.id = p_parent_run_id and r.workspace_id = p_workspace_id and r.user_id = p_user_id
    and r.state in ('review', 'limit', 'failed', 'ended');

  if v_checkpoint is null or jsonb_typeof(v_checkpoint) <> 'object' then
    raise exception 'Saved step not found.' using errcode = 'P0002';
  end if;

  select r.id into strict v_run_id from public.queue_project_workspace_run(
    p_workspace_id, p_user_id, p_use_search, p_use_files, p_parent_run_id, p_feedback
  ) r;

  return query update public.project_workspace_runs r
    set checkpoint = v_checkpoint, parent_step = p_parent_step
    where r.id = v_run_id returning r.*;
end;
$$;

revoke all on function public.queue_project_workspace_run_from_step(uuid, uuid, boolean, boolean, uuid, text, integer)
  from public, anon, authenticated;
grant execute on function public.queue_project_workspace_run_from_step(uuid, uuid, boolean, boolean, uuid, text, integer)
  to service_role;
