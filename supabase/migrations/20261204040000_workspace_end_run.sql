alter table public.project_workspace_runs
  drop constraint project_workspace_runs_state_check,
  add constraint project_workspace_runs_state_check
  check (state in ('queued', 'running', 'paused', 'review', 'limit', 'failed', 'ended'));

create or replace function public.continue_project_workspace_run(
  p_workspace_id uuid,
  p_user_id uuid,
  p_parent_run_id uuid,
  p_feedback text,
  p_use_search boolean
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
  select coalesce(r.steps -> -1, r.checkpoint) into v_checkpoint
  from public.project_workspace_runs r
  where r.id = p_parent_run_id and r.workspace_id = p_workspace_id and r.user_id = p_user_id
    and r.state in ('review', 'limit', 'failed', 'ended');

  if not found or v_checkpoint is null then
    raise exception 'A saved draft is required to continue.' using errcode = 'P0002';
  end if;

  select r.id into strict v_run_id
  from public.enqueue_project_workspace_run(p_workspace_id, p_user_id, p_use_search) r;

  return query update public.project_workspace_runs r
  set parent_run_id = p_parent_run_id, checkpoint = v_checkpoint, feedback = btrim(coalesce(p_feedback, ''))
  where r.id = v_run_id returning r.*;
end;
$$;

