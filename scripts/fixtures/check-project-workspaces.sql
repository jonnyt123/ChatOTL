-- Run on a disposable PostgreSQL instance with an empty database.
create role anon;
create role authenticated;
create role service_role bypassrls;
create schema auth;
create table auth.users (id uuid primary key);
create function auth.uid() returns uuid language sql as
  $$ select nullif(current_setting('request.jwt.claim.sub', true), '')::uuid $$;
grant usage on schema auth to authenticated;
create table public.conversations (
  id uuid primary key default gen_random_uuid(),
  user_id uuid not null references auth.users(id),
  title text not null,
  model text not null
);
create table public.subscriptions (
  user_id uuid primary key references auth.users(id), plan text not null, status text not null
);
grant select, insert on public.conversations to service_role;
grant select on public.subscriptions to service_role;

\ir ../../supabase/migrations/20261204000000_project_workspaces.sql

insert into auth.users values ('11111111-1111-4111-8111-111111111111'), ('22222222-2222-4222-8222-222222222222');
insert into public.subscriptions values ('11111111-1111-4111-8111-111111111111', 'pro', 'active');

set role service_role;
do $$
declare
  v_workspace public.project_workspaces;
begin
  select * into strict v_workspace from public.create_project_workspace(
    '11111111-1111-4111-8111-111111111111', 'Fixture project', 'Build a guide', 'Include a checklist', true
  );
  if not v_workspace.web_search_enabled or not exists (
    select 1 from public.conversations where id = v_workspace.conversation_id and user_id = v_workspace.user_id
  ) then raise exception 'Workspace and chat binding was not saved.'; end if;

  begin
    perform public.create_project_workspace(
      '22222222-2222-4222-8222-222222222222', 'Free project', 'Goal', 'Criteria', false
    );
    raise exception 'Free account was allowed to create a project.';
  exception when insufficient_privilege then null;
  end;

  begin
    perform public.create_project_workspace(
      '11111111-1111-4111-8111-111111111111', 'Invalid project', 'Goal', '   ', false
    );
    raise exception 'Invalid workspace was created.';
  exception when check_violation then null;
  end;
  if (select count(*) from public.conversations) <> 1 then
    raise exception 'A failed workspace creation left an orphan chat.';
  end if;
end;
$$;
reset role;

set role authenticated;
select set_config('request.jwt.claim.sub', '11111111-1111-4111-8111-111111111111', false);
do $$
begin
  if (select count(*) from public.project_workspaces) <> 1 then raise exception 'Owner could not read workspace.'; end if;
  if has_table_privilege('authenticated', 'public.project_workspaces', 'UPDATE') then raise exception 'Unexpected user-side write grant.'; end if;
  if has_function_privilege('authenticated', 'public.create_project_workspace(uuid,text,text,text,boolean)', 'EXECUTE') then
    raise exception 'Workspace creation bypasses the server.';
  end if;
end;
$$;

select set_config('request.jwt.claim.sub', '22222222-2222-4222-8222-222222222222', false);
do $$
begin
  if exists (select 1 from public.project_workspaces) then raise exception 'A different account can read the workspace.'; end if;
end;
$$;
reset role;
