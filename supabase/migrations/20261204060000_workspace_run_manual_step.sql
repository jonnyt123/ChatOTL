create function public.claim_project_workspace_run_scoped(p_run_id uuid, p_user_id uuid)
returns setof public.project_workspace_runs
language plpgsql
security invoker
set search_path = ''
as $$
begin
  if (p_run_id is null) <> (p_user_id is null) then
    raise exception 'Both run and owner are required for a scoped claim.' using errcode = '22023';
  end if;
  update public.project_workspace_runs r set state = 'limit', updated_at = now(), lease_id = null, lease_until = null
  where (p_run_id is null or (r.id = p_run_id and r.user_id = p_user_id)) and r.attempts >= r.max_steps and
    (r.state = 'queued' or (r.state = 'running' and r.lease_until <= now()));

  update public.project_workspace_runs r set state = 'paused', updated_at = now(), lease_id = null, lease_until = null
  where (p_run_id is null or (r.id = p_run_id and r.user_id = p_user_id)) and (r.state = 'queued' or (r.state = 'running' and r.lease_until <= now()))
    and not exists (
      select 1 from public.subscriptions s
      where s.user_id = r.user_id and s.status in ('active', 'trialing')
        and (s.plan = r.plan or (r.plan = 'pro' and s.plan = 'unlimited'))
    );

  return query
  with candidate as (
    select r.id
    from public.project_workspace_runs r join public.subscriptions s on s.user_id = r.user_id
    where (p_run_id is null or (r.id = p_run_id and r.user_id = p_user_id)) and r.attempts < r.max_steps and
      ((r.state = 'queued' and (r.retry_at is null or r.retry_at <= now())) or
        (r.state = 'running' and r.lease_until <= now())) and
      s.status in ('active', 'trialing') and
      (s.plan = r.plan or (r.plan = 'pro' and s.plan = 'unlimited'))
    order by r.updated_at, r.created_at
    limit 1
    for update of r skip locked
  )
  update public.project_workspace_runs r set
    state = 'running', attempts = r.attempts + 1, lease_id = gen_random_uuid(),
    lease_until = now() + interval '2 minutes', retry_at = null, updated_at = now()
  from candidate where r.id = candidate.id returning r.*;
end;
$$;

revoke all on function public.claim_project_workspace_run_scoped(uuid, uuid) from public, anon, authenticated;
grant execute on function public.claim_project_workspace_run_scoped(uuid, uuid) to service_role;

create or replace function public.claim_project_workspace_run()
returns setof public.project_workspace_runs
language sql
security invoker
set search_path = ''
as $$
  select * from public.claim_project_workspace_run_scoped(null, null);
$$;
