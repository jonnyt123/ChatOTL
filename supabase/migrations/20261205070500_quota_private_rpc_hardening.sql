-- Preserve the public RPC contract while keeping its privileged implementation out of the API schema.
-- An authenticated caller can only consume their own quota; no caller-controlled user id.
create schema if not exists private;
grant usage on schema private to authenticated, service_role;
revoke create on schema private from public, anon, authenticated;

create or replace function private.consume_message_quota()
returns jsonb
language plpgsql
security definer
set search_path = ''
as $quota$
declare
  uid uuid := auth.uid();
  effective_plan text;
  message_limit integer;
  used integer;
  month_key date := date_trunc('month', now())::date;
begin
  if uid is null then
    raise exception 'Not authenticated' using errcode = '42501';
  end if;

  select coalesce(
    (select s.plan::text from public.subscriptions s
     where s.user_id = uid and s.status in ('active', 'trialing')
     limit 1), 'free'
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
    return jsonb_build_object('allowed', false, 'plan', effective_plan, 'used', message_limit, 'limit', message_limit);
  end if;

  return jsonb_build_object('allowed', true, 'plan', effective_plan, 'used', used, 'limit', message_limit);
end;
$quota$;

revoke all on function private.consume_message_quota() from public, anon, authenticated;
grant execute on function private.consume_message_quota() to authenticated, service_role;

create or replace function public.consume_message_quota()
returns jsonb
language sql
security invoker
set search_path = ''
as $quota_api$
  select private.consume_message_quota();
$quota_api$;

revoke all on function public.consume_message_quota() from public, anon, authenticated;
grant execute on function public.consume_message_quota() to authenticated, service_role;
