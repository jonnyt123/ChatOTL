alter table public.project_workspace_runs
  add column planning jsonb,
  add constraint project_workspace_runs_planning_check
    check (planning is null or (jsonb_typeof(planning) = 'array' and jsonb_array_length(planning) <= 4));

alter table public.project_workspace_runs
  drop constraint project_workspace_runs_max_steps_check,
  add constraint project_workspace_runs_max_steps_check
    check (max_steps between 1 and (case when brief @> '{"collaborative": true}'::jsonb then 14 else 5 end));
