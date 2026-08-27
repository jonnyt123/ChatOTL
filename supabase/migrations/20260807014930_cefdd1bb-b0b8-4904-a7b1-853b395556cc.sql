CREATE TABLE public.internal_hook_secrets (
  hook text PRIMARY KEY,
  secret text NOT NULL,
  created_at timestamptz NOT NULL DEFAULT now(),
  updated_at timestamptz NOT NULL DEFAULT now()
);

GRANT ALL ON public.internal_hook_secrets TO service_role;

ALTER TABLE public.internal_hook_secrets ENABLE ROW LEVEL SECURITY;

CREATE POLICY "service role manages internal hook secrets"
  ON public.internal_hook_secrets FOR ALL TO service_role
  USING (true) WITH CHECK (true);

CREATE TRIGGER internal_hook_secrets_updated_at
  BEFORE UPDATE ON public.internal_hook_secrets
  FOR EACH ROW EXECUTE FUNCTION public.set_updated_at();

INSERT INTO public.internal_hook_secrets (hook, secret)
VALUES ('seo_audit', encode(gen_random_bytes(32), 'hex'))
ON CONFLICT (hook) DO NOTHING;