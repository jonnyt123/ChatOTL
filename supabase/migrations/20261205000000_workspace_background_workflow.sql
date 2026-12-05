alter table public.project_workspace_runs
  add column workflow_run_id text,
  add column workflow_dispatch_at timestamptz;
