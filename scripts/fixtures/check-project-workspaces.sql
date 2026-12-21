-- Run on disposable PostgreSQL. Reuse the Auth schema if the local service already initialized it.
create role anon;
create role authenticated;
create role service_role bypassrls;
create schema if not exists auth;
create table if not exists auth.users (id uuid primary key);
create or replace function auth.uid() returns uuid language sql as
  $$
    select coalesce(
      nullif(current_setting('request.jwt.claim.sub', true), ''),
      nullif(current_setting('request.jwt.claims', true), '')::jsonb ->> 'sub'
    )::uuid
  $$;
grant usage on schema auth to authenticated;
create table public.conversations (
  id uuid primary key default gen_random_uuid(),
  user_id uuid not null references auth.users(id),
  title text not null,
  model text not null,
  system_prompt text,
  archived boolean not null default false,
  updated_at timestamptz not null default now()
);
-- The disposable conversation fixture also exercises authenticated chat branching.
-- Keep these owner policies explicit; do not replace them with service-role access.
grant select, insert, update, delete on public.conversations to authenticated;
alter table public.conversations enable row level security;
create policy fixture_conversations_owner on public.conversations
  for all to authenticated using ((select auth.uid()) = user_id)
  with check ((select auth.uid()) = user_id);
create table public.messages (
  id uuid primary key default gen_random_uuid(),
  conversation_id uuid not null references public.conversations(id) on delete cascade,
  user_id uuid not null references auth.users(id),
  role text not null check (role in ('user','assistant','system')),
  content text not null,
  model text,
  metadata jsonb,
  created_at timestamptz not null default now()
);
grant select, insert, update, delete on public.messages to authenticated;
alter table public.messages enable row level security;
create policy fixture_messages_owner on public.messages
  for all to authenticated using ((select auth.uid()) = user_id)
  with check ((select auth.uid()) = user_id and exists (
    select 1 from public.conversations c where c.id = conversation_id and c.user_id = (select auth.uid())
  ));
-- Match the hosted database rather than masking enum/text comparison errors.
create type public.subscription_plan as enum ('free', 'pro', 'unlimited');
create table public.subscriptions (
  user_id uuid primary key references auth.users(id), plan public.subscription_plan not null, status text not null
);
grant select, insert on public.conversations to service_role;
grant select, insert on public.subscriptions to service_role;
grant select on public.subscriptions to authenticated;
alter table public.subscriptions enable row level security;
create policy fixture_subscription_owner on public.subscriptions
  for select to authenticated using ((select auth.uid()) = user_id);
-- Production-compatible attachment constraints and owner policies for disposable recovery tests.
create table public.documents (
  id uuid primary key, user_id uuid not null, name text not null,
  status text not null check (status in ('processing','ready','failed')),
  mime_type text not null default 'text/plain',
  storage_path text not null unique default gen_random_uuid()::text,
  size_bytes bigint not null default 0,
  created_at timestamptz not null default now()
);
create table public.conversation_documents (conversation_id uuid not null, document_id uuid not null references public.documents(id) on delete cascade,
  user_id uuid not null, created_at timestamptz not null default now(), primary key (conversation_id, document_id));
create table public.document_chunks (document_id uuid not null references public.documents(id) on delete cascade, user_id uuid not null,
  chunk_index integer not null, content text not null,
  search_vector tsvector generated always as (to_tsvector('english'::regconfig, content)) stored,
  unique (document_id, chunk_index));
grant select, insert, update, delete on public.documents, public.conversation_documents, public.document_chunks to service_role;
grant select, insert, update, delete on public.documents, public.conversation_documents to authenticated;
grant select, insert, delete on public.document_chunks to authenticated;
alter table public.documents enable row level security;
alter table public.conversation_documents enable row level security;
alter table public.document_chunks enable row level security;
create policy fixture_documents_own on public.documents for all to authenticated using (auth.uid() = user_id) with check (auth.uid() = user_id);
create policy fixture_links_own on public.conversation_documents for all to authenticated using (auth.uid() = user_id) with check (auth.uid() = user_id);
create policy fixture_chunks_select on public.document_chunks for select to authenticated using (auth.uid() = user_id);
create policy fixture_chunks_insert on public.document_chunks for insert to authenticated with check (auth.uid() = user_id);
create policy fixture_chunks_delete on public.document_chunks for delete to authenticated using (auth.uid() = user_id);

create table public.user_settings (
  user_id uuid primary key references auth.users(id),
  system_instructions text
);
grant select, insert, update on public.user_settings to authenticated;
alter table public.user_settings enable row level security;
create policy fixture_settings_owner on public.user_settings
  for all to authenticated using ((select auth.uid()) = user_id) with check ((select auth.uid()) = user_id);

\ir ../../supabase/migrations/20261204000000_project_workspaces.sql
\ir ../../supabase/migrations/20261204010000_project_workspace_runs.sql
\ir ../../supabase/migrations/20261204020000_project_workspace_checkpoints.sql
\ir ../../supabase/migrations/20261204030000_workspace_run_backoff.sql
\ir ../../supabase/migrations/20261204040000_workspace_end_run.sql
\ir ../../supabase/migrations/20261204050000_workspace_run_file_sources.sql
\ir ../../supabase/migrations/20261204060000_workspace_run_manual_step.sql
\ir ../../supabase/migrations/20261204070000_workspace_run_saved_steps.sql
\ir ../../supabase/migrations/20261204080000_workspace_required_files.sql
\ir ../../supabase/migrations/20261204090000_workspace_approved_drafts.sql
\ir ../../supabase/migrations/20261204100000_workspace_run_plugin_defaults.sql

insert into auth.users (id) values ('11111111-1111-4111-8111-111111111111'), ('22222222-2222-4222-8222-222222222222');
insert into public.subscriptions values ('11111111-1111-4111-8111-111111111111', 'pro', 'active');
insert into public.user_settings (user_id, system_instructions)
  values ('11111111-1111-4111-8111-111111111111', 'Use short sentences.');
\ir ../../supabase/migrations/20261204110000_chat_idea_buttons.sql
\ir ../../supabase/migrations/20261221000000_auto_read_responses.sql
\ir ../../supabase/migrations/20261204120000_workspace_collaboration.sql
\ir ../../supabase/migrations/20261204130000_launch_collaboration_from_chat.sql
\ir ../../supabase/migrations/20261205000000_workspace_background_workflow.sql
\ir ../../supabase/migrations/20261205051419_workspace_plan_enum_compat.sql
-- Match the production quota table and RLS policy. Only the privileged helper may mutate it.
create table public.usage_monthly (
  user_id uuid not null references auth.users(id),
  month_start date not null,
  messages_used integer not null default 0,
  updated_at timestamptz not null default now(),
  primary key (user_id, month_start)
);
grant select, insert, update on public.usage_monthly to authenticated;
grant select on public.usage_monthly to service_role;
alter table public.usage_monthly enable row level security;
create policy usage_select_own on public.usage_monthly for select to authenticated using ((select auth.uid()) = user_id);
\ir ../../supabase/migrations/20261205070500_quota_private_rpc_hardening.sql
\ir ../../supabase/migrations/20261205081828_workspace_team_planning.sql
do $quota_check$
begin
  if (select prosecdef from pg_proc where oid = 'public.consume_message_quota()'::regprocedure) then
    raise exception 'Public quota RPC must be SECURITY INVOKER';
  end if;
  if not (select prosecdef from pg_proc where oid = 'private.consume_message_quota()'::regprocedure) then
    raise exception 'Quota helper must retain privileged counter access';
  end if;
  if has_function_privilege('anon', 'public.consume_message_quota()', 'EXECUTE')
     or has_function_privilege('anon', 'private.consume_message_quota()', 'EXECUTE') then
    raise exception 'Anonymous quota execution must be denied';
  end if;
end;
$quota_check$;

insert into public.user_settings (user_id) values ('22222222-2222-4222-8222-222222222222');

do $chat_settings$
begin
  if (select count(*) from public.user_settings where chat_idea_buttons) <> 2 then
    raise exception 'Idea buttons should default on for existing and new accounts.';
  end if;
  update public.user_settings set chat_idea_buttons = false
    where user_id = '11111111-1111-4111-8111-111111111111';
  if not exists (select 1 from public.user_settings
    where user_id = '11111111-1111-4111-8111-111111111111'
      and not chat_idea_buttons and system_instructions = 'Use short sentences.') then
    raise exception 'The new preference did not preserve saved writing instructions.';
  end if;
end;
$chat_settings$;

set role service_role;
do $$
declare
  v_workspace public.project_workspaces;
begin
  select * into strict v_workspace from public.create_project_workspace_with_run_defaults(
    '11111111-1111-4111-8111-111111111111', 'Fixture project', 'Build a guide', 'Include a checklist', true,
    array['README.md', 'launch-checklist.md'], true, true
  );
  if not v_workspace.run_web_search_default or not v_workspace.run_files_default then
    raise exception 'Workspace plugin defaults were not saved.';
  end if;
  if v_workspace.required_files is distinct from array['README.md', 'launch-checklist.md'] then
    raise exception 'Required files were not saved with the workspace.';
  end if;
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
    perform public.create_project_workspace_with_files(
      '11111111-1111-4111-8111-111111111111', 'Invalid project', 'Goal', 'Criteria', false,
      array_fill('README.md'::text, array[25])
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
  if has_function_privilege('authenticated', 'public.create_project_workspace_with_files(uuid,text,text,text,boolean,text[])', 'EXECUTE') then
    raise exception 'Required-file workspace creation bypasses the server.';
  end if;
  if has_function_privilege('authenticated', 'public.project_workspace_run_file_ids(uuid,uuid)', 'EXECUTE') then
    raise exception 'An authenticated client can bypass the project file availability check.';
  end if;
  if has_function_privilege('authenticated', 'public.claim_project_workspace_run_scoped(uuid,uuid)', 'EXECUTE') then
    raise exception 'An authenticated client can bypass the workspace runner.';
  end if;
  if has_function_privilege('authenticated', 'public.launch_collaborative_workspace(uuid,uuid,text,text,text)', 'EXECUTE') then
    raise exception 'An authenticated client can bypass the two-AI launch endpoint.';
  end if;
  if has_function_privilege('authenticated', 'public.queue_collaborative_workspace_run(uuid,uuid,boolean,boolean,uuid,text,integer)', 'EXECUTE') then
    raise exception 'An authenticated client can bypass the two-AI run endpoint.';
  end if;
  if has_function_privilege('authenticated', 'public.queue_project_workspace_run_from_step(uuid,uuid,boolean,boolean,uuid,text,integer)', 'EXECUTE') then
    raise exception 'An authenticated client can bypass the saved-step queue.';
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

set role service_role;
do $$
declare
  v_workspace uuid;
  v_run public.project_workspace_runs;
begin
  select id into strict v_workspace from public.project_workspaces;
  select * into strict v_run from public.enqueue_project_workspace_run(v_workspace, '11111111-1111-4111-8111-111111111111', true);
  if v_run.plan <> 'pro' or v_run.max_steps <> 3 or not v_run.use_web_search then
    raise exception 'Run did not retain the paid plan and approved tool.';
  end if;
  update public.project_workspaces set required_files = array['revised-checklist.md'] where id = v_workspace;
  select * into strict v_run from public.claim_project_workspace_run();
  if v_run.brief -> 'requiredFiles' is distinct from '["README.md","launch-checklist.md"]'::jsonb then
    raise exception 'An active run did not retain its original file requirements.';
  end if;
  if v_run.state <> 'running' or v_run.attempts <> 1 or v_run.lease_id is null then
    raise exception 'Invalid first claim.';
  end if;
  if exists (select from public.claim_project_workspace_run()) then
    raise exception 'A leased run was claimed twice.';
  end if;
  update public.project_workspace_runs set lease_until = now() - interval '1 second' where id = v_run.id;
  select * into strict v_run from public.claim_project_workspace_run();
  if v_run.attempts <> 2 then raise exception 'Expired claim did not consume an attempt.'; end if;
end;
$$;
reset role;
update public.subscriptions set status = 'canceled';
update public.project_workspace_runs set lease_until = now() - interval '1 second';
set role service_role;
do $$
begin
  if exists (select from public.claim_project_workspace_run()) then raise exception 'Downgraded user could claim a step.'; end if;
  if (select state from public.project_workspace_runs) <> 'paused' then raise exception 'Downgraded run was not paused.'; end if;
end;
$$;
reset role;
set role authenticated;
select set_config('request.jwt.claim.sub', '22222222-2222-4222-8222-222222222222', false);
do $$
begin
  if exists (select from public.project_workspace_runs) then raise exception 'Other user could read run artifacts.'; end if;
end;
$$;
reset role;

update public.subscriptions set plan = 'unlimited', status = 'active';
update public.project_workspace_runs set state = 'review', steps = '[
  {"artifact":"Prior draft","files":[{"path":"README.md","content":"first draft"}]},
  {"artifact":"Later draft","files":[{"path":"README.md","content":"second draft"}]}
]'::jsonb;
set role service_role;
do $$
declare
  v_parent public.project_workspace_runs;
  v_child public.project_workspace_runs;
begin
  select * into strict v_parent from public.project_workspace_runs;
  begin
    perform public.continue_project_workspace_run(v_parent.workspace_id,
      '22222222-2222-4222-8222-222222222222', v_parent.id, '', false);
    raise exception 'Other user could continue the saved draft.';
  exception when no_data_found then null;
  end;
  select * into strict v_child from public.continue_project_workspace_run(v_parent.workspace_id,
    v_parent.user_id, v_parent.id, '  Refine the checklist.  ', false);
  if v_child.parent_run_id <> v_parent.id or v_child.state <> 'queued' or
     v_child.steps <> '[]'::jsonb or v_child.checkpoint <> (v_parent.steps -> -1) or
     v_child.feedback <> 'Refine the checklist.' or v_child.plan <> 'unlimited' or v_child.max_steps <> 5 then
    raise exception 'Continuation did not preserve the last draft with the current plan.';
  end if;
  if exists (select 1 from public.project_workspace_runs where id = v_parent.id and state <> 'review') then
    raise exception 'Continuing the draft changed the parent run.';
  end if;
  update public.project_workspace_runs set retry_at = now() + interval '3 minutes' where id = v_child.id;
  if exists (select from public.claim_project_workspace_run()) then raise exception 'A deferred run was claimed early.'; end if;
  update public.project_workspace_runs set retry_at = now() - interval '1 second' where id = v_child.id;
  select * into strict v_child from public.claim_project_workspace_run();
  if v_child.state <> 'running' or v_child.attempts <> 1 or v_child.retry_at is not null then
    raise exception 'A deferred run could not be claimed after its retry time.';
  end if;
  update public.project_workspace_runs set state = 'ended', lease_id = null, lease_until = null where id = v_child.id;
  if exists (select from public.claim_project_workspace_run()) then raise exception 'An ended run was claimed again.'; end if;
  select * into strict v_child from public.continue_project_workspace_run(
    v_child.workspace_id, v_child.user_id, v_child.id, 'Continue a preserved draft.', false);
  if v_child.state <> 'queued' or v_child.checkpoint <> (v_parent.steps -> -1) then
    raise exception 'Could not continue the preserved draft after ending a run.';
  end if;
  update public.project_workspace_runs set state = 'ended', created_at = now() - interval '2 days'
  where id = v_child.id;

  begin
    perform public.queue_project_workspace_run_from_step(v_parent.workspace_id,
      '22222222-2222-4222-8222-222222222222', false, false, v_parent.id, '', 1);
    raise exception 'Other user could restore a saved step.';
  exception when no_data_found then null;
  end;
  begin
    perform public.queue_project_workspace_run_from_step(v_parent.workspace_id,
      v_parent.user_id, false, false, v_parent.id, '', 3);
    raise exception 'Could restore a nonexistent saved step.';
  exception when no_data_found then null;
  end;
  select * into strict v_child from public.queue_project_workspace_run_from_step(v_parent.workspace_id,
    v_parent.user_id, false, false, v_parent.id, 'Restore first version.', 1);
  if v_child.parent_run_id is distinct from v_parent.id or v_child.parent_step is distinct from 1 or
     v_child.checkpoint is distinct from (v_parent.steps -> 0) or v_child.steps <> '[]'::jsonb or
     v_child.plan <> 'unlimited' or v_child.state <> 'queued' then
    raise exception 'The saved step did not initialize a new run under the current plan.';
  end if;
  if (select steps from public.project_workspace_runs where id = v_parent.id) is distinct from v_parent.steps then
    raise exception 'Restoring an earlier step changed the source run.';
  end if;
end;
$$;
reset role;

update public.project_workspace_runs set state = 'ended', created_at = now() - interval '2 days';
set role service_role;
do $$
declare
  v_workspace public.project_workspaces;
  v_job public.project_workspace_runs;
  v_owner_doc uuid := gen_random_uuid();
  v_foreign_doc uuid := gen_random_uuid();
begin
  select * into strict v_workspace from public.project_workspaces;
  insert into public.documents (id, user_id, name, status) values
    (v_owner_doc, v_workspace.user_id, 'owned.txt', 'ready'),
    (v_foreign_doc, '22222222-2222-4222-8222-222222222222', 'foreigner.txt', 'ready');
  insert into public.conversation_documents (conversation_id, document_id, user_id) values
    (v_workspace.conversation_id, v_owner_doc, v_workspace.user_id),
    (v_workspace.conversation_id, v_foreign_doc, v_workspace.user_id);
  insert into public.document_chunks (document_id, user_id, chunk_index, content) values
    (v_owner_doc, v_workspace.user_id, 0, repeat('a', 1800)),
    (v_owner_doc, v_workspace.user_id, 1, 'second'),
    (v_owner_doc, v_workspace.user_id, 2, 'unselected third'),
    (v_foreign_doc, '22222222-2222-4222-8222-222222222222', 0, 'foreign data');
  if public.project_workspace_run_file_ids(v_workspace.id, v_workspace.user_id) <> array[v_owner_doc] or
     cardinality(public.project_workspace_run_file_ids(v_workspace.id, '22222222-2222-4222-8222-222222222222')) <> 0 then
    raise exception 'File availability did not respect workspace ownership.';
  end if;
  select * into strict v_job from public.queue_project_workspace_run(v_workspace.id, v_workspace.user_id, false, true);
  if v_job.source_document_ids <> array[v_owner_doc] then raise exception 'File consent escaped the owner boundary.'; end if;
  if exists (select from public.claim_project_workspace_run_scoped(v_job.id, '22222222-2222-4222-8222-222222222222')) then
    raise exception 'A scoped claim accepted another owner.';
  end if;
  update public.project_workspace_runs set retry_at = now() + interval '1 minute' where id = v_job.id;
  if exists (select from public.claim_project_workspace_run_scoped(v_job.id, v_workspace.user_id)) then
    raise exception 'A scoped claim bypassed retry backoff.';
  end if;
  update public.project_workspace_runs set retry_at = now() - interval '1 second' where id = v_job.id;
  select * into strict v_job from public.claim_project_workspace_run_scoped(v_job.id, v_workspace.user_id);
  if exists (select from public.claim_project_workspace_run_scoped(v_job.id, v_workspace.user_id)) then
    raise exception 'A scoped claim reused an active lease.';
  end if;
  if (select count(*) from public.load_project_workspace_file_excerpts(v_job.id, v_job.lease_id)) <> 2 or
    (select max(length(excerpt)) from public.load_project_workspace_file_excerpts(v_job.id, v_job.lease_id)) <> 1500 then
    raise exception 'The file excerpt limits were not enforced.';
  end if;
  if exists (select from public.load_project_workspace_file_excerpts(v_job.id, gen_random_uuid())) then
    raise exception 'A mismatched claim could read excerpts.';
  end if;
  delete from public.conversation_documents where document_id = v_owner_doc;
  if exists (select from public.load_project_workspace_file_excerpts(v_job.id, v_job.lease_id)) then
    raise exception 'A detached document was still readable.';
  end if;

  update public.project_workspace_runs set attempts = max_steps, lease_until = now() - interval '1 second'
  where id = v_job.id;
  if exists (select from public.claim_project_workspace_run_scoped(v_job.id, v_workspace.user_id)) then
    raise exception 'A scoped claim exceeded the attempt budget.';
  end if;
  if not exists (select from public.project_workspace_runs where id = v_job.id and state = 'limit' and lease_id is null) then
    raise exception 'Manual runner did not close an exhausted run.';
  end if;
end;
$$;
reset role;


-- Exercise the committed migration on the disposable schema.
\if :{?ranked_migration}
\i :ranked_migration
\else
\ir ../../supabase/migrations/20261209104417_rank_document_chunks_v1.sql
\endif

\ir benchmark-ranked-retrieval.sql

-- Validate removal and transactional recovery on the disposable schema.
begin;
\ir ../../supabase/pending/rollback_rank_document_chunks_v1.sql
do $$ begin if to_regprocedure('public.rank_document_chunks_v1(uuid[],text)') is not null then raise exception 'rollback failed'; end if; end $$;
rollback;
do $$ begin if to_regprocedure('public.rank_document_chunks_v1(uuid[],text)') is null then raise exception 'transactional recovery failed'; end if; end $$;
