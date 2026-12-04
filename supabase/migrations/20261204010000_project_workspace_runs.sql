create table public.project_workspace_runs (
  id uuid primary key default gen_random_uuid(),
  workspace_id uuid not null references public.project_workspaces(id) on delete cascade,
  user_id uuid not null references auth.users(id) on delete cascade,
  plan text not null check (plan in ('pro', 'unlimited')),
  brief jsonb not null,
  use_web_search boolean not null default false,
  state text not null default 'queued' check (state in ('queued', 'running', 'paused', 'review', 'limit', 'failed')),
  max_steps integer not null check (max_steps between 1 and 5),
  attempts integer not null default 0 check (attempts >= 0 and attempts <= max_steps),
  steps jsonb not null default '[]'::jsonb,
  lease_id uuid,
  lease_until timestamptz,
  last_error text,
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);

create unique index project_workspace_runs_one_open on public.project_workspace_runs (workspace_id)
  where state in ('queued', 'running', 'paused');
create index project_workspace_runs_queue on public.project_workspace_runs (created_at)
  where state in ('queued', 'running');
create index project_workspace_runs_owner_history on public.project_workspace_runs (user_id, created_at desc);
alter table public.project_workspace_runs enable row level security;
revoke all on table public.project_workspace_runs from public, anon, authenticated;
grant select on table public.project_workspace_runs to authenticated;
grant select, insert, update, delete on table public.project_workspace_runs to service_role;
create policy project_workspace_runs_read_own on public.project_workspace_runs
  for select to authenticated using ((select auth.uid()) = user_id);

create function public.enqueue_project_workspace_run(p_workspace_id uuid, p_user_id uuid, p_use_search boolean)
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
    jsonb_build_object('title', v_workspace.title, 'goal', v_workspace.goal, 'criteria', v_workspace.completion_criteria),
    p_use_search, case when v_plan = 'unlimited' then 5 else 3 end)
  returning *;
end;
$$;

create function public.claim_project_workspace_run()
returns setof public.project_workspace_runs
language plpgsql
security invoker
set search_path = ''
as $$
begin
  update public.project_workspace_runs r set state = 'limit', updated_at = now(), lease_id = null, lease_until = null
  where r.attempts >= r.max_steps and
    (r.state = 'queued' or (r.state = 'running' and r.lease_until <= now()));

  update public.project_workspace_runs r set state = 'paused', updated_at = now(), lease_id = null, lease_until = null
  where (r.state = 'queued' or (r.state = 'running' and r.lease_until <= now()))
    and not exists (
      select 1 from public.subscriptions s
      where s.user_id = r.user_id and s.status in ('active', 'trialing')
        and (s.plan = r.plan or (r.plan = 'pro' and s.plan = 'unlimited'))
    );

  return query
  with candidate as (
    select r.id
    from public.project_workspace_runs r join public.subscriptions s on s.user_id = r.user_id
    where r.attempts < r.max_steps and
      (r.state = 'queued' or (r.state = 'running' and r.lease_until <= now())) and
      s.status in ('active', 'trialing') and
      (s.plan = r.plan or (r.plan = 'pro' and s.plan = 'unlimited'))
    order by r.updated_at, r.created_at
    limit 1
    for update of r skip locked
  )
  update public.project_workspace_runs r set
    state = 'running', attempts = r.attempts + 1, lease_id = gen_random_uuid(),
    lease_until = now() + interval '2 minutes', updated_at = now()
  from candidate where r.id = candidate.id returning r.*;
end;
$$;

revoke all on function public.enqueue_project_workspace_run(uuid, uuid, boolean) from public, anon, authenticated;
revoke all on function public.claim_project_workspace_run() from public, anon, authenticated;
grant execute on function public.enqueue_project_workspace_run(uuid, uuid, boolean) to service_role;
grant execute on function public.claim_project_workspace_run() to service_role;
