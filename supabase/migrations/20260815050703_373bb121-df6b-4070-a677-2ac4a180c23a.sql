CREATE TYPE public.fusion_status AS ENUM ('analyzing', 'needs_review', 'ready', 'failed');
CREATE TYPE public.fusion_item_type AS ENUM ('fact','preference','goal','constraint','decision','rejected_option','person','date','amount','requirement','action_item','open_question','outcome','important_note');
CREATE TYPE public.fusion_origin AS ENUM ('user_stated','assistant_suggested','agreed_decision','derived','user_override');
CREATE TYPE public.fusion_conflict_resolution AS ENUM ('unresolved','earlier','later','both','custom');

CREATE TABLE public.context_fusions (
  id uuid NOT NULL DEFAULT gen_random_uuid() PRIMARY KEY,
  user_id uuid NOT NULL REFERENCES auth.users(id) ON DELETE CASCADE,
  conversation_id uuid REFERENCES public.conversations(id) ON DELETE SET NULL,
  name text NOT NULL DEFAULT 'Fusion',
  status public.fusion_status NOT NULL DEFAULT 'analyzing',
  error_message text,
  schema_version integer NOT NULL DEFAULT 1,
  snapshot_at timestamp with time zone,
  created_at timestamp with time zone NOT NULL DEFAULT now(),
  updated_at timestamp with time zone NOT NULL DEFAULT now()
);
GRANT SELECT, INSERT, UPDATE, DELETE ON public.context_fusions TO authenticated;
GRANT ALL ON public.context_fusions TO service_role;
ALTER TABLE public.context_fusions ENABLE ROW LEVEL SECURITY;
CREATE POLICY "own fusions" ON public.context_fusions FOR ALL TO authenticated
  USING (user_id = (select auth.uid())) WITH CHECK (user_id = (select auth.uid()));

CREATE TABLE public.context_fusion_sources (
  id uuid NOT NULL DEFAULT gen_random_uuid() PRIMARY KEY,
  fusion_id uuid NOT NULL REFERENCES public.context_fusions(id) ON DELETE CASCADE,
  user_id uuid NOT NULL REFERENCES auth.users(id) ON DELETE CASCADE,
  source_conversation_id uuid REFERENCES public.conversations(id) ON DELETE SET NULL,
  source_title text NOT NULL,
  message_count integer NOT NULL DEFAULT 0,
  last_source_message_at timestamp with time zone,
  created_at timestamp with time zone NOT NULL DEFAULT now()
);
GRANT SELECT, INSERT, UPDATE, DELETE ON public.context_fusion_sources TO authenticated;
GRANT ALL ON public.context_fusion_sources TO service_role;
ALTER TABLE public.context_fusion_sources ENABLE ROW LEVEL SECURITY;
CREATE POLICY "own fusion sources" ON public.context_fusion_sources FOR ALL TO authenticated
  USING (user_id = (select auth.uid())) WITH CHECK (user_id = (select auth.uid()));

CREATE TABLE public.context_fusion_items (
  id uuid NOT NULL DEFAULT gen_random_uuid() PRIMARY KEY,
  fusion_id uuid NOT NULL REFERENCES public.context_fusions(id) ON DELETE CASCADE,
  user_id uuid NOT NULL REFERENCES auth.users(id) ON DELETE CASCADE,
  type public.fusion_item_type NOT NULL,
  text text NOT NULL,
  origin_type public.fusion_origin NOT NULL DEFAULT 'derived',
  confidence numeric NOT NULL DEFAULT 0.5,
  user_confirmed boolean NOT NULL DEFAULT false,
  is_active boolean NOT NULL DEFAULT true,
  created_at timestamp with time zone NOT NULL DEFAULT now(),
  updated_at timestamp with time zone NOT NULL DEFAULT now()
);
GRANT SELECT, INSERT, UPDATE, DELETE ON public.context_fusion_items TO authenticated;
GRANT ALL ON public.context_fusion_items TO service_role;
ALTER TABLE public.context_fusion_items ENABLE ROW LEVEL SECURITY;
CREATE POLICY "own fusion items" ON public.context_fusion_items FOR ALL TO authenticated
  USING (user_id = (select auth.uid())) WITH CHECK (user_id = (select auth.uid()));

CREATE TABLE public.context_fusion_item_sources (
  id uuid NOT NULL DEFAULT gen_random_uuid() PRIMARY KEY,
  fusion_item_id uuid NOT NULL REFERENCES public.context_fusion_items(id) ON DELETE CASCADE,
  user_id uuid NOT NULL REFERENCES auth.users(id) ON DELETE CASCADE,
  source_conversation_id uuid REFERENCES public.conversations(id) ON DELETE SET NULL,
  source_message_id uuid REFERENCES public.messages(id) ON DELETE SET NULL,
  source_title text,
  created_at timestamp with time zone NOT NULL DEFAULT now()
);
GRANT SELECT, INSERT, UPDATE, DELETE ON public.context_fusion_item_sources TO authenticated;
GRANT ALL ON public.context_fusion_item_sources TO service_role;
ALTER TABLE public.context_fusion_item_sources ENABLE ROW LEVEL SECURITY;
CREATE POLICY "own fusion item sources" ON public.context_fusion_item_sources FOR ALL TO authenticated
  USING (user_id = (select auth.uid())) WITH CHECK (user_id = (select auth.uid()));

CREATE TABLE public.context_fusion_conflicts (
  id uuid NOT NULL DEFAULT gen_random_uuid() PRIMARY KEY,
  fusion_id uuid NOT NULL REFERENCES public.context_fusions(id) ON DELETE CASCADE,
  user_id uuid NOT NULL REFERENCES auth.users(id) ON DELETE CASCADE,
  label text NOT NULL,
  earlier_item_id uuid REFERENCES public.context_fusion_items(id) ON DELETE CASCADE,
  later_item_id uuid REFERENCES public.context_fusion_items(id) ON DELETE CASCADE,
  recommended public.fusion_conflict_resolution NOT NULL DEFAULT 'later',
  resolution public.fusion_conflict_resolution NOT NULL DEFAULT 'unresolved',
  custom_text text,
  resolved_at timestamp with time zone,
  created_at timestamp with time zone NOT NULL DEFAULT now(),
  updated_at timestamp with time zone NOT NULL DEFAULT now()
);
GRANT SELECT, INSERT, UPDATE, DELETE ON public.context_fusion_conflicts TO authenticated;
GRANT ALL ON public.context_fusion_conflicts TO service_role;
ALTER TABLE public.context_fusion_conflicts ENABLE ROW LEVEL SECURITY;
CREATE POLICY "own fusion conflicts" ON public.context_fusion_conflicts FOR ALL TO authenticated
  USING (user_id = (select auth.uid())) WITH CHECK (user_id = (select auth.uid()));

CREATE INDEX context_fusions_user_idx ON public.context_fusions (user_id, created_at DESC);
CREATE INDEX context_fusions_conversation_idx ON public.context_fusions (conversation_id);
CREATE INDEX context_fusion_sources_fusion_idx ON public.context_fusion_sources (fusion_id);
CREATE UNIQUE INDEX context_fusion_sources_unique_idx ON public.context_fusion_sources (fusion_id, source_conversation_id);
CREATE INDEX context_fusion_items_fusion_idx ON public.context_fusion_items (fusion_id, type);
CREATE INDEX context_fusion_item_sources_item_idx ON public.context_fusion_item_sources (fusion_item_id);
CREATE INDEX context_fusion_conflicts_fusion_idx ON public.context_fusion_conflicts (fusion_id);

CREATE TRIGGER context_fusions_updated_at BEFORE UPDATE ON public.context_fusions
  FOR EACH ROW EXECUTE FUNCTION public.set_updated_at();
CREATE TRIGGER context_fusion_items_updated_at BEFORE UPDATE ON public.context_fusion_items
  FOR EACH ROW EXECUTE FUNCTION public.set_updated_at();
CREATE TRIGGER context_fusion_conflicts_updated_at BEFORE UPDATE ON public.context_fusion_conflicts
  FOR EACH ROW EXECUTE FUNCTION public.set_updated_at();