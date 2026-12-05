-- Private project briefs and project-specific chat tool preferences.
create table public.project_workspaces (
  id uuid primary key default gen_random_uuid(),
  user_id uuid not null references auth.users(id) on delete cascade,
  conversation_id uuid not null unique references public.conversations(id) on delete cascade,
  title text not null check (char_length(btrim(title)) between 1 and 100),
  goal text not null check (char_length(btrim(goal)) between 1 and 4000),
  completion_criteria text not null check (char_length(btrim(completion_criteria)) between 1 and 4000),
  status text not null default 'in_progress' check (status in ('in_progress', 'complete')),
  web_search_enabled boolean not null default false,
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);
create index project_workspaces_owner_updated_idx on public.project_workspaces (user_id, updated_at desc);
alter table public.project_workspaces enable row level security;

revoke all on table public.project_workspaces from public, anon, authenticated;
grant select on table public.project_workspaces to authenticated;
grant select, insert, update, delete on table public.project_workspaces to service_role;
create policy project_workspaces_read_own on public.project_workspaces
  for select to authenticated using ((select auth.uid()) = user_id);

-- The API supplies the verified Auth user ID. Create both records or neither.
create function public.create_project_workspace(
  p_user_id uuid,
  p_title text,
  p_goal text,
  p_completion_criteria text,
  p_web_search_enabled boolean
)
returns setof public.project_workspaces
language plpgsql
security invoker
set search_path = ''
as $$
declare
  v_conversation_id uuid;
begin
  if not exists (
    select 1 from public.subscriptions
    where user_id = p_user_id and plan in ('pro', 'unlimited') and status in ('active', 'trialing')
  ) then
    raise exception 'A paid plan is required to create a workspace.' using errcode = '42501';
  end if;

  insert into public.conversations (user_id, title, model)
  values (p_user_id, p_title, 'deepseek-chat')
  returning id into v_conversation_id;

  return query
    insert into public.project_workspaces (user_id, conversation_id, title, goal, completion_criteria, web_search_enabled)
    values (p_user_id, v_conversation_id, p_title, p_goal, p_completion_criteria, p_web_search_enabled)
    returning *;
end;
$$;
revoke all on function public.create_project_workspace(uuid, text, text, text, boolean)
  from public, anon, authenticated;
grant execute on function public.create_project_workspace(uuid, text, text, text, boolean) to service_role;
