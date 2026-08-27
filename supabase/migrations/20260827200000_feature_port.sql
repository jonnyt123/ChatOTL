-- ChatOTL feature port: files/RAG, Context Fusion, subscriptions, usage limits, and image generation.
-- Additive only: existing conversations/messages tables are reused and left intact.

create extension if not exists pgcrypto;

create table if not exists public.documents (
  id uuid primary key default gen_random_uuid(),
  user_id uuid not null references auth.users(id) on delete cascade,
  name text not null,
  mime_type text not null,
  storage_path text not null unique,
  size_bytes bigint not null default 0,
  status text not null default 'ready' check (status in ('processing','ready','failed')),
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);

create table if not exists public.document_chunks (
  id bigserial primary key,
  document_id uuid not null references public.documents(id) on delete cascade,
  user_id uuid not null references auth.users(id) on delete cascade,
  chunk_index integer not null,
  content text not null,
  search_vector tsvector generated always as (to_tsvector('english', coalesce(content, ''))) stored,
  created_at timestamptz not null default now(),
  unique(document_id, chunk_index)
);

create index if not exists document_chunks_document_id_idx on public.document_chunks(document_id);
create index if not exists document_chunks_user_id_idx on public.document_chunks(user_id);
create index if not exists document_chunks_search_idx on public.document_chunks using gin(search_vector);

create table if not exists public.conversation_documents (
  conversation_id uuid not null references public.conversations(id) on delete cascade,
  document_id uuid not null references public.documents(id) on delete cascade,
  user_id uuid not null references auth.users(id) on delete cascade,
  created_at timestamptz not null default now(),
  primary key (conversation_id, document_id)
);

create table if not exists public.context_fusions (
  id uuid primary key default gen_random_uuid(),
  user_id uuid not null references auth.users(id) on delete cascade,
  conversation_id uuid not null unique references public.conversations(id) on delete cascade,
  context_text text not null,
  created_at timestamptz not null default now()
);

create table if not exists public.context_fusion_sources (
  fusion_id uuid not null references public.context_fusions(id) on delete cascade,
  source_conversation_id uuid not null references public.conversations(id) on delete cascade,
  user_id uuid not null references auth.users(id) on delete cascade,
  source_title text not null,
  created_at timestamptz not null default now(),
  primary key (fusion_id, source_conversation_id)
);

create table if not exists public.subscriptions (
  user_id uuid primary key references auth.users(id) on delete cascade,
  plan text not null default 'free' check (plan in ('free','pro','unlimited')),
  status text not null default 'inactive',
  stripe_customer_id text unique,
  stripe_subscription_id text unique,
  current_period_end timestamptz,
  cancel_at_period_end boolean not null default false,
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);

create table if not exists public.usage_monthly (
  user_id uuid not null references auth.users(id) on delete cascade,
  month_start date not null,
  messages_used integer not null default 0 check (messages_used >= 0),
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now(),
  primary key (user_id, month_start)
);

create table if not exists public.image_generations (
  id uuid primary key default gen_random_uuid(),
  user_id uuid not null references auth.users(id) on delete cascade,
  conversation_id uuid references public.conversations(id) on delete cascade,
  user_message_id uuid references public.messages(id) on delete set null,
  assistant_message_id uuid references public.messages(id) on delete set null,
  status text not null default 'pending' check (status in ('pending','processing','ready','failed','moderated')),
  original_prompt text not null,
  generation_prompt text not null,
  provider text not null default 'bfl',
  model text not null default 'flux-2-pro',
  width integer not null default 1024,
  height integer not null default 1024,
  provider_request_id text,
  provider_polling_url text,
  storage_path text,
  output_mime_type text,
  error_code text,
  created_at timestamptz not null default now(),
  started_at timestamptz,
  completed_at timestamptz,
  updated_at timestamptz not null default now()
);

create index if not exists image_generations_conversation_idx on public.image_generations(conversation_id, created_at);

-- Private buckets. Object paths always begin with the authenticated user's UUID.
insert into storage.buckets (id, name, public)
values ('chatotl-files', 'chatotl-files', false)
on conflict (id) do nothing;

insert into storage.buckets (id, name, public)
values ('generated-images', 'generated-images', false)
on conflict (id) do nothing;

alter table public.documents enable row level security;
alter table public.document_chunks enable row level security;
alter table public.conversation_documents enable row level security;
alter table public.context_fusions enable row level security;
alter table public.context_fusion_sources enable row level security;
alter table public.subscriptions enable row level security;
alter table public.usage_monthly enable row level security;
alter table public.image_generations enable row level security;

-- Documents and chunks.
drop policy if exists "documents_select_own" on public.documents;
create policy "documents_select_own" on public.documents for select using (auth.uid() = user_id);
drop policy if exists "documents_insert_own" on public.documents;
create policy "documents_insert_own" on public.documents for insert with check (auth.uid() = user_id);
drop policy if exists "documents_update_own" on public.documents;
create policy "documents_update_own" on public.documents for update using (auth.uid() = user_id) with check (auth.uid() = user_id);
drop policy if exists "documents_delete_own" on public.documents;
create policy "documents_delete_own" on public.documents for delete using (auth.uid() = user_id);

drop policy if exists "document_chunks_select_own" on public.document_chunks;
create policy "document_chunks_select_own" on public.document_chunks for select using (auth.uid() = user_id);
drop policy if exists "document_chunks_insert_own" on public.document_chunks;
create policy "document_chunks_insert_own" on public.document_chunks for insert with check (auth.uid() = user_id);
drop policy if exists "document_chunks_delete_own" on public.document_chunks;
create policy "document_chunks_delete_own" on public.document_chunks for delete using (auth.uid() = user_id);

drop policy if exists "conversation_documents_own" on public.conversation_documents;
create policy "conversation_documents_own" on public.conversation_documents for all using (auth.uid() = user_id) with check (auth.uid() = user_id);

-- Context Fusion provenance.
drop policy if exists "context_fusions_own" on public.context_fusions;
create policy "context_fusions_own" on public.context_fusions for all using (auth.uid() = user_id) with check (auth.uid() = user_id);
drop policy if exists "context_fusion_sources_own" on public.context_fusion_sources;
create policy "context_fusion_sources_own" on public.context_fusion_sources for all using (auth.uid() = user_id) with check (auth.uid() = user_id);

-- Billing and usage are readable by the account owner. Webhook writes use the service role.
drop policy if exists "subscriptions_select_own" on public.subscriptions;
create policy "subscriptions_select_own" on public.subscriptions for select using (auth.uid() = user_id);
drop policy if exists "usage_select_own" on public.usage_monthly;
create policy "usage_select_own" on public.usage_monthly for select using (auth.uid() = user_id);

-- Image-generation metadata is private to its owner; server-side service role writes results.
drop policy if exists "image_generations_select_own" on public.image_generations;
create policy "image_generations_select_own" on public.image_generations for select using (auth.uid() = user_id);
drop policy if exists "image_generations_insert_own" on public.image_generations;
create policy "image_generations_insert_own" on public.image_generations for insert with check (auth.uid() = user_id);
drop policy if exists "image_generations_update_own" on public.image_generations;
create policy "image_generations_update_own" on public.image_generations for update using (auth.uid() = user_id) with check (auth.uid() = user_id);

-- Private Storage access. Admin/service-role writes bypass these policies.
drop policy if exists "chatotl_files_select_own" on storage.objects;
create policy "chatotl_files_select_own" on storage.objects for select to authenticated
using (bucket_id = 'chatotl-files' and (storage.foldername(name))[1] = auth.uid()::text);
drop policy if exists "chatotl_files_insert_own" on storage.objects;
create policy "chatotl_files_insert_own" on storage.objects for insert to authenticated
with check (bucket_id = 'chatotl-files' and (storage.foldername(name))[1] = auth.uid()::text);
drop policy if exists "chatotl_files_delete_own" on storage.objects;
create policy "chatotl_files_delete_own" on storage.objects for delete to authenticated
using (bucket_id = 'chatotl-files' and (storage.foldername(name))[1] = auth.uid()::text);

drop policy if exists "generated_images_select_own" on storage.objects;
create policy "generated_images_select_own" on storage.objects for select to authenticated
using (bucket_id = 'generated-images' and (storage.foldername(name))[1] = auth.uid()::text);

-- Atomic monthly message-limit enforcement. Existing public pricing is preserved:
-- Free = 10/month, Pro = 1,000/month, Unlimited = fair-use ceiling of 100,000/month.
create or replace function public.consume_message_quota()
returns jsonb
language plpgsql
security definer
set search_path = public
as $$
declare
  uid uuid := auth.uid();
  effective_plan text;
  message_limit integer;
  used integer;
  month_key date := date_trunc('month', now())::date;
begin
  if uid is null then
    raise exception 'Not authenticated';
  end if;

  select coalesce(
    (select s.plan
       from public.subscriptions s
      where s.user_id = uid
        and s.status in ('active', 'trialing')
      limit 1),
    'free'
  ) into effective_plan;

  message_limit := case effective_plan
    when 'pro' then 1000
    when 'unlimited' then 100000
    else 10
  end;

  insert into public.usage_monthly (user_id, month_start, messages_used, updated_at)
  values (uid, month_key, 1, now())
  on conflict (user_id, month_start)
  do update set messages_used = public.usage_monthly.messages_used + 1, updated_at = now()
  returning messages_used into used;

  if used > message_limit then
    update public.usage_monthly
       set messages_used = greatest(messages_used - 1, 0), updated_at = now()
     where user_id = uid and month_start = month_key;

    return jsonb_build_object(
      'allowed', false,
      'plan', effective_plan,
      'used', message_limit,
      'limit', message_limit
    );
  end if;

  return jsonb_build_object(
    'allowed', true,
    'plan', effective_plan,
    'used', used,
    'limit', message_limit
  );
end;
$$;

grant execute on function public.consume_message_quota() to authenticated;
