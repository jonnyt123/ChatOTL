alter table public.ai_request_events enable row level security;

drop policy if exists "Deny all user access to ai_request_events" on public.ai_request_events;

create policy "Deny all user access to ai_request_events"
  on public.ai_request_events for all
  to authenticated
  using (false)
  with check (false);