alter table public.project_workspaces
  add column approved_run_id uuid references public.project_workspace_runs(id) on delete set null,
  add column approved_step integer check (approved_step > 0);
