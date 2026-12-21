alter table public.user_settings
  add column if not exists auto_read_responses boolean not null default false;
