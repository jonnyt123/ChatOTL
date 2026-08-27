CREATE TABLE public.prompt_presets (
  id uuid NOT NULL DEFAULT gen_random_uuid() PRIMARY KEY,
  user_id uuid NOT NULL REFERENCES auth.users(id) ON DELETE CASCADE,
  name text NOT NULL DEFAULT 'Untitled preset',
  instructions text NOT NULL DEFAULT '',
  is_default boolean NOT NULL DEFAULT false,
  created_at timestamp with time zone NOT NULL DEFAULT now(),
  updated_at timestamp with time zone NOT NULL DEFAULT now()
);

CREATE INDEX prompt_presets_user_id_updated_at_idx ON public.prompt_presets (user_id, updated_at DESC);
CREATE UNIQUE INDEX prompt_presets_one_default_per_user ON public.prompt_presets (user_id) WHERE is_default;

GRANT SELECT, INSERT, UPDATE, DELETE ON public.prompt_presets TO authenticated;
GRANT ALL ON public.prompt_presets TO service_role;

ALTER TABLE public.prompt_presets ENABLE ROW LEVEL SECURITY;

CREATE POLICY prompt_presets_all_own ON public.prompt_presets
  FOR ALL TO authenticated
  USING (auth.uid() = user_id)
  WITH CHECK (auth.uid() = user_id);

CREATE POLICY prompt_presets_select_owner ON public.prompt_presets
  FOR SELECT TO authenticated
  USING (public.is_owner(auth.uid()));

CREATE TRIGGER prompt_presets_set_updated_at
  BEFORE UPDATE ON public.prompt_presets
  FOR EACH ROW EXECUTE FUNCTION public.set_updated_at();