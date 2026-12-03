alter table public.project_workspace_runs
  add column parent_run_id uuid references public.project_workspace_runs(id) on delete set null,
  add column checkpoint jsonb check (checkpoint is null or jsonb_typeof(checkpoint) = 'object'),
  add column feedback text not null default '' check (char_length(feedback) <= 2000);

create index project_workspace_runs_parent_idx on public.project_workspace_runs(parent_run_id)
  where parent_run_id is not null;

create function public.continue_project_workspace_run(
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
    and r.state in ('review', 'limit', 'failed');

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

revoke all on function public.continue_project_workspace_run(uuid, uuid, uuid, text, boolean)
  from public, anon, authenticated;
grant execute on function public.continue_project_workspace_run(uuid, uuid, uuid, text, boolean) to service_role;
