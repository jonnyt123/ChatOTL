-- ============ types ============
CREATE TYPE public.subscription_plan AS ENUM ('free', 'pro', 'unlimited');

-- ============ subscriptions ============
CREATE TABLE public.subscriptions (
  id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  user_id uuid NOT NULL REFERENCES auth.users(id) ON DELETE CASCADE,
  plan public.subscription_plan NOT NULL DEFAULT 'free',
  status text NOT NULL DEFAULT 'active',
  stripe_customer_id text,
  stripe_subscription_id text,
  stripe_price_id text,
  billing_interval text,
  environment text NOT NULL DEFAULT 'sandbox',
  current_period_start timestamptz,
  current_period_end timestamptz,
  cancel_at_period_end boolean NOT NULL DEFAULT false,
  canceled_at timestamptz,
  created_at timestamptz NOT NULL DEFAULT now(),
  updated_at timestamptz NOT NULL DEFAULT now()
);

GRANT SELECT ON public.subscriptions TO authenticated;
GRANT ALL ON public.subscriptions TO service_role;
ALTER TABLE public.subscriptions ENABLE ROW LEVEL SECURITY;

CREATE POLICY subscriptions_select_own ON public.subscriptions
  FOR SELECT TO authenticated USING (auth.uid() = user_id);
CREATE POLICY subscriptions_select_owner ON public.subscriptions
  FOR SELECT TO authenticated USING (public.is_owner(auth.uid()));

CREATE UNIQUE INDEX subscriptions_stripe_subscription_id_key
  ON public.subscriptions (stripe_subscription_id)
  WHERE stripe_subscription_id IS NOT NULL;
CREATE UNIQUE INDEX subscriptions_free_row_key
  ON public.subscriptions (user_id, environment)
  WHERE stripe_subscription_id IS NULL;
CREATE INDEX subscriptions_user_id_idx ON public.subscriptions (user_id);
CREATE INDEX subscriptions_customer_idx ON public.subscriptions (stripe_customer_id);

CREATE TRIGGER subscriptions_updated_at BEFORE UPDATE ON public.subscriptions
  FOR EACH ROW EXECUTE FUNCTION public.set_updated_at();

-- ============ ai usage ============
CREATE TABLE public.ai_usage (
  id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  user_id uuid NOT NULL REFERENCES auth.users(id) ON DELETE CASCADE,
  usage_period_start timestamptz NOT NULL,
  usage_period_end timestamptz NOT NULL,
  message_count integer NOT NULL DEFAULT 0,
  created_at timestamptz NOT NULL DEFAULT now(),
  updated_at timestamptz NOT NULL DEFAULT now()
);

GRANT SELECT ON public.ai_usage TO authenticated;
GRANT ALL ON public.ai_usage TO service_role;
ALTER TABLE public.ai_usage ENABLE ROW LEVEL SECURITY;

CREATE POLICY ai_usage_select_own ON public.ai_usage
  FOR SELECT TO authenticated USING (auth.uid() = user_id);
CREATE POLICY ai_usage_select_owner ON public.ai_usage
  FOR SELECT TO authenticated USING (public.is_owner(auth.uid()));

CREATE UNIQUE INDEX ai_usage_user_period_key ON public.ai_usage (user_id, usage_period_start);

CREATE TRIGGER ai_usage_updated_at BEFORE UPDATE ON public.ai_usage
  FOR EACH ROW EXECUTE FUNCTION public.set_updated_at();

-- ============ abuse protection log ============
CREATE TABLE public.ai_request_events (
  id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  user_id uuid NOT NULL REFERENCES auth.users(id) ON DELETE CASCADE,
  created_at timestamptz NOT NULL DEFAULT now()
);

GRANT ALL ON public.ai_request_events TO service_role;
ALTER TABLE public.ai_request_events ENABLE ROW LEVEL SECURITY;

CREATE INDEX ai_request_events_user_time_idx ON public.ai_request_events (user_id, created_at DESC);

-- ============ helpers ============
CREATE OR REPLACE FUNCTION public.plan_message_limit(_plan public.subscription_plan)
RETURNS integer LANGUAGE sql IMMUTABLE SET search_path = public AS $$
  SELECT CASE _plan WHEN 'free' THEN 25 WHEN 'pro' THEN 1000 ELSE -1 END;
$$;

CREATE OR REPLACE FUNCTION public.plan_from_price(_price_id text)
RETURNS public.subscription_plan LANGUAGE sql IMMUTABLE SET search_path = public AS $$
  SELECT CASE
    WHEN _price_id LIKE 'pro%' THEN 'pro'::public.subscription_plan
    WHEN _price_id LIKE 'unlimited%' THEN 'unlimited'::public.subscription_plan
    ELSE 'free'::public.subscription_plan
  END;
$$;

CREATE OR REPLACE FUNCTION public.effective_subscription(_user_id uuid, _environment text)
RETURNS public.subscriptions LANGUAGE sql STABLE SECURITY DEFINER SET search_path = public AS $$
  SELECT * FROM public.subscriptions s
  WHERE s.user_id = _user_id AND s.environment = _environment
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
$$;

CREATE OR REPLACE FUNCTION public.get_my_entitlements(_environment text DEFAULT 'sandbox')
RETURNS jsonb LANGUAGE plpgsql STABLE SECURITY DEFINER SET search_path = public AS $$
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

  sub := public.effective_subscription(uid, _environment);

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
END; $$;

CREATE OR REPLACE FUNCTION public.consume_ai_message(_user_id uuid, _environment text DEFAULT 'sandbox')
RETURNS jsonb LANGUAGE plpgsql SECURITY DEFINER SET search_path = public AS $$
DECLARE
  sub public.subscriptions;
  eff_plan public.subscription_plan := 'free';
  period_start timestamptz;
  period_end timestamptz;
  lim integer;
  used integer;
  entitled boolean := false;
  burst integer;
  per_minute integer;
BEGIN
  DELETE FROM public.ai_request_events
    WHERE user_id = _user_id AND created_at < now() - interval '1 day';
  SELECT count(*) INTO burst FROM public.ai_request_events
    WHERE user_id = _user_id AND created_at > now() - interval '10 seconds';
  SELECT count(*) INTO per_minute FROM public.ai_request_events
    WHERE user_id = _user_id AND created_at > now() - interval '1 minute';
  IF burst >= 6 OR per_minute >= 40 THEN
    RETURN jsonb_build_object('allowed', false, 'reason', 'rate_limited');
  END IF;

  sub := public.effective_subscription(_user_id, _environment);
  IF sub.id IS NOT NULL AND sub.stripe_subscription_id IS NOT NULL THEN
    entitled :=
      (sub.status IN ('active', 'trialing', 'past_due')
        AND (sub.current_period_end IS NULL OR sub.current_period_end > now()))
      OR (sub.current_period_end IS NOT NULL AND sub.current_period_end > now() AND sub.cancel_at_period_end);
  END IF;

  IF entitled THEN
    eff_plan := sub.plan;
    period_start := COALESCE(sub.current_period_start, date_trunc('month', now()));
    period_end := COALESCE(sub.current_period_end, date_trunc('month', now()) + interval '1 month');
  ELSE
    period_start := date_trunc('month', now());
    period_end := period_start + interval '1 month';
  END IF;

  lim := public.plan_message_limit(eff_plan);

  INSERT INTO public.ai_usage (user_id, usage_period_start, usage_period_end, message_count)
  VALUES (_user_id, period_start, period_end, 0)
  ON CONFLICT (user_id, usage_period_start) DO UPDATE SET usage_period_end = EXCLUDED.usage_period_end
  RETURNING message_count INTO used;

  IF lim >= 0 AND used >= lim THEN
    RETURN jsonb_build_object(
      'allowed', false, 'reason', 'limit_reached', 'plan', eff_plan,
      'usage', used, 'usageLimit', lim, 'remaining', 0, 'periodEnd', period_end
    );
  END IF;

  UPDATE public.ai_usage SET message_count = message_count + 1
    WHERE user_id = _user_id AND usage_period_start = period_start
    RETURNING message_count INTO used;

  INSERT INTO public.ai_request_events (user_id) VALUES (_user_id);

  RETURN jsonb_build_object(
    'allowed', true, 'plan', eff_plan, 'usage', used,
    'usageLimit', CASE WHEN lim < 0 THEN NULL ELSE lim END,
    'remaining', CASE WHEN lim < 0 THEN NULL ELSE GREATEST(lim - used, 0) END,
    'unlimited', lim < 0, 'periodStart', period_start, 'periodEnd', period_end
  );
END; $$;

CREATE OR REPLACE FUNCTION public.release_ai_message(_user_id uuid, _period_start timestamptz)
RETURNS void LANGUAGE sql SECURITY DEFINER SET search_path = public AS $$
  UPDATE public.ai_usage SET message_count = GREATEST(message_count - 1, 0)
  WHERE user_id = _user_id AND usage_period_start = _period_start;
$$;

REVOKE ALL ON FUNCTION public.consume_ai_message(uuid, text) FROM PUBLIC, anon, authenticated;
REVOKE ALL ON FUNCTION public.release_ai_message(uuid, timestamptz) FROM PUBLIC, anon, authenticated;
REVOKE ALL ON FUNCTION public.effective_subscription(uuid, text) FROM PUBLIC, anon, authenticated;
GRANT EXECUTE ON FUNCTION public.consume_ai_message(uuid, text) TO service_role;
GRANT EXECUTE ON FUNCTION public.release_ai_message(uuid, timestamptz) TO service_role;
GRANT EXECUTE ON FUNCTION public.effective_subscription(uuid, text) TO service_role;
GRANT EXECUTE ON FUNCTION public.get_my_entitlements(text) TO authenticated, service_role;
GRANT EXECUTE ON FUNCTION public.plan_message_limit(public.subscription_plan) TO authenticated, service_role;
GRANT EXECUTE ON FUNCTION public.plan_from_price(text) TO service_role;

-- ============ signup: free plan + throwaway-email guard ============
CREATE OR REPLACE FUNCTION public.handle_new_user()
RETURNS trigger LANGUAGE plpgsql SECURITY DEFINER SET search_path = public AS $$
DECLARE
  domain text := lower(split_part(COALESCE(NEW.email, ''), '@', 2));
BEGIN
  IF domain = ANY (ARRAY[
    'mailinator.com','guerrillamail.com','10minutemail.com','tempmail.com',
    'temp-mail.org','yopmail.com','trashmail.com','sharklasers.com',
    'getnada.com','dispostable.com','maildrop.cc','fakeinbox.com'
  ]) THEN
    RAISE EXCEPTION 'Please sign up with a permanent email address.';
  END IF;

  INSERT INTO public.profiles (id, email, display_name)
  VALUES (NEW.id, NEW.email, COALESCE(NEW.raw_user_meta_data->>'display_name', split_part(NEW.email, '@', 1)))
  ON CONFLICT (id) DO NOTHING;
  INSERT INTO public.user_settings (user_id) VALUES (NEW.id) ON CONFLICT (user_id) DO NOTHING;

  INSERT INTO public.subscriptions (user_id, plan, status, environment)
  VALUES (NEW.id, 'free', 'active', 'sandbox') ON CONFLICT DO NOTHING;
  INSERT INTO public.subscriptions (user_id, plan, status, environment)
  VALUES (NEW.id, 'free', 'active', 'live') ON CONFLICT DO NOTHING;

  RETURN NEW;
END; $$;

-- Backfill free rows for existing accounts.
INSERT INTO public.subscriptions (user_id, plan, status, environment)
SELECT u.id, 'free', 'active', e.env FROM auth.users u
CROSS JOIN (VALUES ('sandbox'), ('live')) AS e(env)
ON CONFLICT DO NOTHING;