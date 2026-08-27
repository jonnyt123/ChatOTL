CREATE SCHEMA IF NOT EXISTS private;
GRANT USAGE ON SCHEMA private TO authenticated, service_role;

-- Private copies of the role helpers (used inside RLS policies)
CREATE OR REPLACE FUNCTION private.is_owner(_user_id uuid)
RETURNS boolean LANGUAGE sql STABLE SECURITY DEFINER SET search_path = public
AS $$ SELECT EXISTS (SELECT 1 FROM public.user_roles WHERE user_id = _user_id AND role = 'owner') $$;

CREATE OR REPLACE FUNCTION private.has_role(_user_id uuid, _role public.app_role)
RETURNS boolean LANGUAGE sql STABLE SECURITY DEFINER SET search_path = public
AS $$ SELECT EXISTS (SELECT 1 FROM public.user_roles WHERE user_id = _user_id AND role = _role) $$;

CREATE OR REPLACE FUNCTION private.claim_ownership(_user_id uuid)
RETURNS boolean LANGUAGE plpgsql SECURITY DEFINER SET search_path = public
AS $$
BEGIN
  IF _user_id IS NULL THEN RETURN false; END IF;
  IF EXISTS (SELECT 1 FROM public.user_roles WHERE role = 'owner') THEN RETURN false; END IF;
  INSERT INTO public.user_roles (user_id, role) VALUES (_user_id, 'owner')
    ON CONFLICT (user_id, role) DO NOTHING;
  RETURN true;
END; $$;

REVOKE ALL ON FUNCTION private.is_owner(uuid) FROM PUBLIC;
REVOKE ALL ON FUNCTION private.has_role(uuid, public.app_role) FROM PUBLIC;
REVOKE ALL ON FUNCTION private.claim_ownership(uuid) FROM PUBLIC;
GRANT EXECUTE ON FUNCTION private.is_owner(uuid) TO authenticated, service_role;
GRANT EXECUTE ON FUNCTION private.has_role(uuid, public.app_role) TO authenticated, service_role;
GRANT EXECUTE ON FUNCTION private.claim_ownership(uuid) TO service_role;

-- Repoint policies to the private helper
DROP POLICY IF EXISTS ai_inference_log_select_owner ON public.ai_inference_log;
CREATE POLICY ai_inference_log_select_owner ON public.ai_inference_log FOR SELECT TO authenticated USING (private.is_owner(auth.uid()));

DROP POLICY IF EXISTS ai_usage_select_owner ON public.ai_usage;
CREATE POLICY ai_usage_select_owner ON public.ai_usage FOR SELECT TO authenticated USING (private.is_owner(auth.uid()));

DROP POLICY IF EXISTS conversations_select_owner ON public.conversations;
CREATE POLICY conversations_select_owner ON public.conversations FOR SELECT TO authenticated USING (private.is_owner(auth.uid()));

DROP POLICY IF EXISTS error_logs_owner_delete ON public.error_logs;
CREATE POLICY error_logs_owner_delete ON public.error_logs FOR DELETE TO authenticated USING (private.is_owner(auth.uid()));

DROP POLICY IF EXISTS error_logs_owner_select ON public.error_logs;
CREATE POLICY error_logs_owner_select ON public.error_logs FOR SELECT TO authenticated USING (private.is_owner(auth.uid()));

DROP POLICY IF EXISTS messages_select_owner ON public.messages;
CREATE POLICY messages_select_owner ON public.messages FOR SELECT TO authenticated USING (private.is_owner(auth.uid()));

DROP POLICY IF EXISTS profiles_select_owner ON public.profiles;
CREATE POLICY profiles_select_owner ON public.profiles FOR SELECT TO authenticated USING (private.is_owner(auth.uid()));

DROP POLICY IF EXISTS prompt_presets_select_owner ON public.prompt_presets;
CREATE POLICY prompt_presets_select_owner ON public.prompt_presets FOR SELECT TO authenticated USING (private.is_owner(auth.uid()));

DROP POLICY IF EXISTS "Owner can read seo audit runs" ON public.seo_audit_runs;
CREATE POLICY "Owner can read seo audit runs" ON public.seo_audit_runs FOR SELECT TO authenticated USING (private.is_owner(auth.uid()));

DROP POLICY IF EXISTS subscriptions_select_owner ON public.subscriptions;
CREATE POLICY subscriptions_select_owner ON public.subscriptions FOR SELECT TO authenticated USING (private.is_owner(auth.uid()));

DROP POLICY IF EXISTS user_settings_select_owner ON public.user_settings;
DROP POLICY IF EXISTS settings_select_owner ON public.user_settings;
CREATE POLICY settings_select_owner ON public.user_settings FOR SELECT TO authenticated USING (private.is_owner(auth.uid()));

DROP POLICY IF EXISTS roles_select_own ON public.user_roles;
CREATE POLICY roles_select_own ON public.user_roles FOR SELECT TO authenticated USING ((auth.uid() = user_id) OR private.is_owner(auth.uid()));

-- Remove the public, signed-in-callable SECURITY DEFINER helpers
DROP FUNCTION IF EXISTS public.is_owner(uuid);
DROP FUNCTION IF EXISTS public.claim_ownership();

-- has_role stays in public for server-side role checks but no longer definer-exposed to signed-in users
DROP FUNCTION IF EXISTS public.has_role(uuid, public.app_role);

-- Entitlements summary now runs with the caller's own privileges (RLS applies)
CREATE OR REPLACE FUNCTION public.get_my_entitlements(_environment text DEFAULT 'sandbox'::text)
RETURNS jsonb
LANGUAGE plpgsql
STABLE
SECURITY INVOKER
SET search_path = public
AS $function$
DECLARE
  uid uuid := auth.uid();
  sub public.subscriptions;
  eff_plan public.subscription_plan := 'free';
  eff_status text := 'active';
  period_start timestamptz;
  period_end timestamptz;
  used integer := 0;
  lim integer;
  entitled boolean := false;
BEGIN
  IF uid IS NULL THEN RETURN NULL; END IF;

  SELECT * INTO sub FROM public.subscriptions s
  WHERE s.user_id = uid AND s.environment = _environment
  ORDER BY
    CASE
      WHEN s.stripe_subscription_id IS NOT NULL
        AND (
          (s.status IN ('active', 'trialing', 'past_due')
            AND (s.current_period_end IS NULL OR s.current_period_end > now()))
          OR (s.status IN ('canceled', 'unpaid', 'incomplete_expired')
            AND s.current_period_end > now() AND s.cancel_at_period_end)
        )
      THEN 0 ELSE 1
    END,
    CASE s.plan WHEN 'unlimited' THEN 0 WHEN 'pro' THEN 1 ELSE 2 END,
    s.updated_at DESC
  LIMIT 1;

  IF sub.id IS NOT NULL AND sub.stripe_subscription_id IS NOT NULL THEN
    entitled :=
      (sub.status IN ('active', 'trialing', 'past_due')
        AND (sub.current_period_end IS NULL OR sub.current_period_end > now()))
      OR (sub.current_period_end IS NOT NULL AND sub.current_period_end > now() AND sub.cancel_at_period_end);
  END IF;

  IF entitled THEN
    eff_plan := sub.plan;
    eff_status := sub.status;
    period_start := COALESCE(sub.current_period_start, date_trunc('month', now()));
    period_end := COALESCE(sub.current_period_end, date_trunc('month', now()) + interval '1 month');
  ELSE
    period_start := date_trunc('month', now());
    period_end := period_start + interval '1 month';
    IF sub.id IS NOT NULL AND sub.stripe_subscription_id IS NOT NULL THEN
      eff_status := sub.status;
    END IF;
  END IF;

  SELECT u.message_count INTO used FROM public.ai_usage u
    WHERE u.user_id = uid AND u.usage_period_start = period_start;
  used := COALESCE(used, 0);
  lim := public.plan_message_limit(eff_plan);

  RETURN jsonb_build_object(
    'plan', eff_plan,
    'subscriptionStatus', eff_status,
    'billingInterval', CASE WHEN entitled THEN sub.billing_interval ELSE NULL END,
    'periodStart', period_start,
    'periodEnd', period_end,
    'usage', used,
    'usageLimit', CASE WHEN lim < 0 THEN NULL ELSE lim END,
    'unlimited', lim < 0,
    'remaining', CASE WHEN lim < 0 THEN NULL ELSE GREATEST(lim - used, 0) END,
    'canSendMessage', lim < 0 OR used < lim,
    'cancelAtPeriodEnd', CASE WHEN entitled THEN sub.cancel_at_period_end ELSE false END,
    'canceledAt', CASE WHEN entitled THEN sub.canceled_at ELSE NULL END,
    'currentPeriodEnd', CASE WHEN entitled THEN sub.current_period_end ELSE NULL END,
    'hasPaidSubscription', entitled
  );
END; $function$;

REVOKE ALL ON FUNCTION public.get_my_entitlements(text) FROM PUBLIC;
GRANT EXECUTE ON FUNCTION public.get_my_entitlements(text) TO authenticated, service_role;