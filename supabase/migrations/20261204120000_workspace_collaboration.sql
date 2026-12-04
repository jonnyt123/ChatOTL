alter table public.project_workspace_runs
  drop constraint project_workspace_runs_max_steps_check,
  add constraint project_workspace_runs_max_steps_check
    check (max_steps between 1 and (case when brief @> '{"collaborative": true}'::jsonb then 10 else 5 end));

create function public.queue_collaborative_workspace_run(
  p_workspace_id uuid, p_user_id uuid, p_use_search boolean, p_use_files boolean,
  p_parent_run_id uuid, p_feedback text, p_parent_step integer
)
returns setof public.project_workspace_runs
language plpgsql
security invoker
set search_path = ''
as $$
declare
  v_run_id uuid;
begin
  if p_parent_step is null then
    select r.id into strict v_run_id from public.queue_project_workspace_run(
      p_workspace_id, p_user_id, p_use_search, p_use_files, p_parent_run_id, p_feedback
    ) r;
  else
    select r.id into strict v_run_id from public.queue_project_workspace_run_from_step(
      p_workspace_id, p_user_id, p_use_search, p_use_files, p_parent_run_id, p_feedback, p_parent_step
    ) r;
  end if;

  return query update public.project_workspace_runs r
    set brief = r.brief || '{"collaborative": true}'::jsonb, max_steps = r.max_steps * 2
    where r.id = v_run_id returning r.*;
end;
$$;

revoke all on function public.queue_collaborative_workspace_run(uuid, uuid, boolean, boolean, uuid, text, integer)
  from public, anon, authenticated;
grant execute on function public.queue_collaborative_workspace_run(uuid, uuid, boolean, boolean, uuid, text, integer)
  to service_role;
