-- =========================================================
-- AI cost attribution: pricing registry + usage ledger
-- =========================================================

CREATE TYPE public.ai_operation_type AS ENUM (
  'chat_completion','chat_stream','embedding','vision','ocr',
  'rag_query','rerank','title_generation','regeneration','system_internal'
);

CREATE TYPE public.ai_feature AS ENUM (
  'chat','regenerate','conversation_title','file_analysis','vision_transcription',
  'knowledge_base_index','knowledge_base_reindex','knowledge_base_query',
  'rag_generation','mcp','admin_test','other'
);

CREATE TYPE public.ai_cost_status AS ENUM ('known','estimated','pricing_missing','free');

CREATE TABLE public.ai_model_pricing (
  id uuid NOT NULL DEFAULT gen_random_uuid() PRIMARY KEY,
  provider text NOT NULL,
  model text NOT NULL,
  effective_from timestamptz NOT NULL DEFAULT now(),
  currency text NOT NULL DEFAULT 'USD',
  input_per_million numeric(18,10),
  output_per_million numeric(18,10),
  cached_input_per_million numeric(18,10),
  reasoning_per_million numeric(18,10),
  embedding_per_million numeric(18,10),
  per_image numeric(18,10),
  per_page numeric(18,10),
  per_request numeric(18,10),
  notes text,
  created_at timestamptz NOT NULL DEFAULT now(),
  updated_at timestamptz NOT NULL DEFAULT now(),
  UNIQUE (provider, model, effective_from)
);

CREATE INDEX ai_model_pricing_lookup_idx
  ON public.ai_model_pricing (provider, model, effective_from DESC);

GRANT SELECT ON public.ai_model_pricing TO authenticated;
GRANT ALL ON public.ai_model_pricing TO service_role;
ALTER TABLE public.ai_model_pricing ENABLE ROW LEVEL SECURITY;

CREATE POLICY ai_model_pricing_select_owner ON public.ai_model_pricing
  FOR SELECT TO authenticated USING (private.is_owner(auth.uid()));

CREATE TRIGGER ai_model_pricing_updated_at
  BEFORE UPDATE ON public.ai_model_pricing
  FOR EACH ROW EXECUTE FUNCTION public.set_updated_at();

CREATE TABLE public.ai_usage_events (
  id uuid NOT NULL DEFAULT gen_random_uuid() PRIMARY KEY,
  created_at timestamptz NOT NULL DEFAULT now(),
  user_id uuid REFERENCES auth.users(id) ON DELETE SET NULL,
  conversation_id uuid,
  message_id uuid,
  knowledge_base_id uuid,
  knowledge_document_id uuid,
  request_id text,
  trace_id uuid,
  provider text NOT NULL,
  model text NOT NULL,
  operation_type public.ai_operation_type NOT NULL,
  feature public.ai_feature NOT NULL DEFAULT 'other',
  subscription_plan public.subscription_plan,
  input_tokens integer,
  output_tokens integer,
  cached_input_tokens integer,
  reasoning_tokens integer,
  total_tokens integer,
  embedding_tokens integer,
  embedding_dimensions integer,
  embedding_count integer,
  vision_images integer,
  vision_pages integer,
  vision_input_tokens integer,
  vision_output_tokens integer,
  rag_chunks_retrieved integer,
  rag_query_count integer,
  request_count integer NOT NULL DEFAULT 1,
  provider_cost_usd numeric(18,10),
  estimated_cost_usd numeric(18,10),
  final_cost_usd numeric(18,10),
  cost_status public.ai_cost_status NOT NULL DEFAULT 'pricing_missing',
  pricing_id uuid REFERENCES public.ai_model_pricing(id) ON DELETE SET NULL,
  currency text NOT NULL DEFAULT 'USD',
  latency_ms integer,
  time_to_first_token_ms integer,
  status text NOT NULL DEFAULT 'success',
  error_code text,
  metadata jsonb NOT NULL DEFAULT '{}'::jsonb
);

CREATE INDEX ai_usage_events_created_at_idx ON public.ai_usage_events (created_at DESC);
CREATE INDEX ai_usage_events_user_idx ON public.ai_usage_events (user_id);
CREATE INDEX ai_usage_events_user_created_idx ON public.ai_usage_events (user_id, created_at DESC);
CREATE INDEX ai_usage_events_conversation_idx ON public.ai_usage_events (conversation_id);
CREATE INDEX ai_usage_events_provider_idx ON public.ai_usage_events (provider);
CREATE INDEX ai_usage_events_model_idx ON public.ai_usage_events (model);
CREATE INDEX ai_usage_events_operation_idx ON public.ai_usage_events (operation_type);
CREATE INDEX ai_usage_events_plan_idx ON public.ai_usage_events (subscription_plan);
CREATE INDEX ai_usage_events_status_idx ON public.ai_usage_events (status);
CREATE INDEX ai_usage_events_feature_idx ON public.ai_usage_events (feature);
CREATE INDEX ai_usage_events_trace_idx ON public.ai_usage_events (trace_id);

CREATE UNIQUE INDEX ai_usage_events_request_operation_key
  ON public.ai_usage_events (request_id, operation_type)
  WHERE request_id IS NOT NULL;

GRANT SELECT ON public.ai_usage_events TO authenticated;
GRANT ALL ON public.ai_usage_events TO service_role;
ALTER TABLE public.ai_usage_events ENABLE ROW LEVEL SECURITY;

CREATE POLICY ai_usage_events_select_own ON public.ai_usage_events
  FOR SELECT TO authenticated USING (auth.uid() = user_id);

CREATE POLICY ai_usage_events_select_owner ON public.ai_usage_events
  FOR SELECT TO authenticated USING (private.is_owner(auth.uid()));

CREATE VIEW public.ai_cost_daily WITH (security_invoker = true) AS
SELECT
  (created_at AT TIME ZONE 'UTC')::date AS day,
  count(*)::bigint AS requests,
  count(DISTINCT user_id)::bigint AS users,
  COALESCE(sum(input_tokens), 0)::bigint AS input_tokens,
  COALESCE(sum(output_tokens), 0)::bigint AS output_tokens,
  COALESCE(sum(total_tokens), 0)::bigint AS total_tokens,
  COALESCE(sum(final_cost_usd), 0)::numeric(18,10) AS cost,
  count(*) FILTER (WHERE cost_status = 'pricing_missing')::bigint AS pricing_missing
FROM public.ai_usage_events
GROUP BY 1;

CREATE VIEW public.ai_cost_by_provider WITH (security_invoker = true) AS
SELECT
  (created_at AT TIME ZONE 'UTC')::date AS day,
  provider,
  count(*)::bigint AS requests,
  COALESCE(sum(total_tokens), 0)::bigint AS total_tokens,
  COALESCE(sum(final_cost_usd), 0)::numeric(18,10) AS cost,
  count(*) FILTER (WHERE cost_status = 'pricing_missing')::bigint AS pricing_missing
FROM public.ai_usage_events
GROUP BY 1, 2;

CREATE VIEW public.ai_cost_by_model WITH (security_invoker = true) AS
SELECT
  (created_at AT TIME ZONE 'UTC')::date AS day,
  provider,
  model,
  count(*)::bigint AS requests,
  COALESCE(sum(input_tokens), 0)::bigint AS input_tokens,
  COALESCE(sum(output_tokens), 0)::bigint AS output_tokens,
  COALESCE(sum(final_cost_usd), 0)::numeric(18,10) AS cost,
  count(*) FILTER (WHERE cost_status = 'pricing_missing')::bigint AS pricing_missing
FROM public.ai_usage_events
GROUP BY 1, 2, 3;

CREATE VIEW public.ai_cost_by_plan WITH (security_invoker = true) AS
SELECT
  (created_at AT TIME ZONE 'UTC')::date AS day,
  subscription_plan AS plan,
  count(DISTINCT user_id)::bigint AS users,
  count(*)::bigint AS requests,
  COALESCE(sum(total_tokens), 0)::bigint AS total_tokens,
  COALESCE(sum(final_cost_usd), 0)::numeric(18,10) AS cost
FROM public.ai_usage_events
GROUP BY 1, 2;

CREATE VIEW public.ai_cost_by_feature WITH (security_invoker = true) AS
SELECT
  (created_at AT TIME ZONE 'UTC')::date AS day,
  feature,
  count(*)::bigint AS requests,
  COALESCE(sum(final_cost_usd), 0)::numeric(18,10) AS cost
FROM public.ai_usage_events
GROUP BY 1, 2;

CREATE VIEW public.ai_cost_by_user WITH (security_invoker = true) AS
SELECT
  date_trunc('month', created_at AT TIME ZONE 'UTC')::date AS month,
  user_id,
  max(subscription_plan::text) AS plan,
  count(*) FILTER (WHERE operation_type IN ('chat_completion','chat_stream','regeneration'))::bigint AS messages,
  count(*)::bigint AS requests,
  COALESCE(sum(input_tokens), 0)::bigint AS input_tokens,
  COALESCE(sum(output_tokens), 0)::bigint AS output_tokens,
  COALESCE(sum(vision_images), 0)::bigint AS vision_images,
  COALESCE(sum(vision_pages), 0)::bigint AS vision_pages,
  COALESCE(sum(embedding_count), 0)::bigint AS embedding_count,
  COALESCE(sum(final_cost_usd), 0)::numeric(18,10) AS cost
FROM public.ai_usage_events
WHERE user_id IS NOT NULL
GROUP BY 1, 2;

GRANT SELECT ON public.ai_cost_daily TO authenticated;
GRANT SELECT ON public.ai_cost_by_provider TO authenticated;
GRANT SELECT ON public.ai_cost_by_model TO authenticated;
GRANT SELECT ON public.ai_cost_by_plan TO authenticated;
GRANT SELECT ON public.ai_cost_by_feature TO authenticated;
GRANT SELECT ON public.ai_cost_by_user TO authenticated;
GRANT SELECT ON public.ai_cost_daily TO service_role;
GRANT SELECT ON public.ai_cost_by_provider TO service_role;
GRANT SELECT ON public.ai_cost_by_model TO service_role;
GRANT SELECT ON public.ai_cost_by_plan TO service_role;
GRANT SELECT ON public.ai_cost_by_feature TO service_role;
GRANT SELECT ON public.ai_cost_by_user TO service_role;

CREATE OR REPLACE FUNCTION public.ai_cost_percentiles(
  _start timestamptz DEFAULT (now() - interval '30 days'),
  _end timestamptz DEFAULT now()
)
RETURNS TABLE (
  scope text,
  active_users bigint,
  total_cost numeric,
  p50 numeric,
  p75 numeric,
  p90 numeric,
  p95 numeric,
  p99 numeric
)
LANGUAGE sql
STABLE
SET search_path = public
AS $$
  WITH per_user AS (
    SELECT
      user_id,
      COALESCE(max(subscription_plan::text), 'unknown') AS plan,
      COALESCE(sum(final_cost_usd), 0)::numeric AS cost
    FROM public.ai_usage_events
    WHERE created_at >= _start AND created_at < _end AND user_id IS NOT NULL
    GROUP BY user_id
  )
  SELECT
    'all'::text,
    count(*)::bigint,
    COALESCE(sum(cost), 0)::numeric,
    percentile_cont(0.50) WITHIN GROUP (ORDER BY cost)::numeric,
    percentile_cont(0.75) WITHIN GROUP (ORDER BY cost)::numeric,
    percentile_cont(0.90) WITHIN GROUP (ORDER BY cost)::numeric,
    percentile_cont(0.95) WITHIN GROUP (ORDER BY cost)::numeric,
    percentile_cont(0.99) WITHIN GROUP (ORDER BY cost)::numeric
  FROM per_user
  UNION ALL
  SELECT
    plan,
    count(*)::bigint,
    COALESCE(sum(cost), 0)::numeric,
    percentile_cont(0.50) WITHIN GROUP (ORDER BY cost)::numeric,
    percentile_cont(0.75) WITHIN GROUP (ORDER BY cost)::numeric,
    percentile_cont(0.90) WITHIN GROUP (ORDER BY cost)::numeric,
    percentile_cont(0.95) WITHIN GROUP (ORDER BY cost)::numeric,
    percentile_cont(0.99) WITHIN GROUP (ORDER BY cost)::numeric
  FROM per_user
  GROUP BY plan;
$$;

REVOKE ALL ON FUNCTION public.ai_cost_percentiles(timestamptz, timestamptz) FROM PUBLIC;
GRANT EXECUTE ON FUNCTION public.ai_cost_percentiles(timestamptz, timestamptz) TO authenticated;
GRANT EXECUTE ON FUNCTION public.ai_cost_percentiles(timestamptz, timestamptz) TO service_role;