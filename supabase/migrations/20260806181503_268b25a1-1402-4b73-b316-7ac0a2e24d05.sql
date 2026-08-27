CREATE TABLE public.ai_inference_log (
  id uuid NOT NULL DEFAULT gen_random_uuid() PRIMARY KEY,
  user_id uuid NOT NULL REFERENCES auth.users(id) ON DELETE CASCADE,
  conversation_id uuid,
  model text NOT NULL,
  destination text NOT NULL DEFAULT 'api.openai.com',
  plan public.subscription_plan NOT NULL DEFAULT 'free',
  status text NOT NULL DEFAULT 'started',
  error_code text,
  input_tokens integer,
  output_tokens integer,
  total_tokens integer,
  created_at timestamp with time zone NOT NULL DEFAULT now(),
  updated_at timestamp with time zone NOT NULL DEFAULT now()
);

GRANT ALL ON public.ai_inference_log TO service_role;
GRANT SELECT ON public.ai_inference_log TO authenticated;

ALTER TABLE public.ai_inference_log ENABLE ROW LEVEL SECURITY;

CREATE POLICY "ai_inference_log_select_own" ON public.ai_inference_log
  FOR SELECT TO authenticated USING (auth.uid() = user_id);

CREATE POLICY "ai_inference_log_select_owner" ON public.ai_inference_log
  FOR SELECT TO authenticated USING (public.is_owner(auth.uid()));

CREATE INDEX ai_inference_log_user_created_idx ON public.ai_inference_log (user_id, created_at DESC);

CREATE TRIGGER ai_inference_log_updated_at
  BEFORE UPDATE ON public.ai_inference_log
  FOR EACH ROW EXECUTE FUNCTION public.set_updated_at();