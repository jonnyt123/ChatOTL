alter table public.user_settings
  add column if not exists chat_idea_buttons boolean not null default true;
