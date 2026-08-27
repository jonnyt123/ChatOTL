ALTER TYPE public.ai_operation_type ADD VALUE IF NOT EXISTS 'image_generation';
ALTER TYPE public.ai_feature ADD VALUE IF NOT EXISTS 'image_generation';

DO $$
BEGIN
  IF NOT EXISTS (SELECT 1 FROM pg_type WHERE typname = 'image_generation_status') THEN
    CREATE TYPE public.image_generation_status AS ENUM ('pending','processing','succeeded','failed','moderated','canceled');
  END IF;
END $$;

CREATE TABLE IF NOT EXISTS public.image_generations (
  id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  user_id uuid NOT NULL REFERENCES auth.users(id) ON DELETE CASCADE,
  conversation_id uuid REFERENCES public.conversations(id) ON DELETE CASCADE,
  message_id uuid REFERENCES public.messages(id) ON DELETE SET NULL,
  prompt text NOT NULL,
  revised_prompt text,
  negative_prompt text,
  aspect_ratio text NOT NULL DEFAULT '1:1',
  model text NOT NULL,
  provider text NOT NULL DEFAULT 'bfl',
  provider_job_id text,
  status public.image_generation_status NOT NULL DEFAULT 'pending',
  storage_path text,
  width integer,
  height integer,
  seed bigint,
  error_message text,
  duration_ms integer,
  created_at timestamptz NOT NULL DEFAULT now(),
  updated_at timestamptz NOT NULL DEFAULT now(),
  completed_at timestamptz
);

CREATE INDEX IF NOT EXISTS image_generations_user_created_idx
  ON public.image_generations (user_id, created_at DESC);
CREATE INDEX IF NOT EXISTS image_generations_conversation_idx
  ON public.image_generations (conversation_id, created_at);
CREATE INDEX IF NOT EXISTS image_generations_status_idx
  ON public.image_generations (status)
  WHERE status IN ('pending','processing');

GRANT SELECT, DELETE ON public.image_generations TO authenticated;
GRANT ALL ON public.image_generations TO service_role;

ALTER TABLE public.image_generations ENABLE ROW LEVEL SECURITY;

DROP POLICY IF EXISTS image_generations_select_own ON public.image_generations;
CREATE POLICY image_generations_select_own ON public.image_generations
  FOR SELECT TO authenticated USING (user_id = auth.uid());

DROP POLICY IF EXISTS image_generations_delete_own ON public.image_generations;
CREATE POLICY image_generations_delete_own ON public.image_generations
  FOR DELETE TO authenticated USING (user_id = auth.uid());

DROP TRIGGER IF EXISTS image_generations_set_updated_at ON public.image_generations;
CREATE TRIGGER image_generations_set_updated_at
  BEFORE UPDATE ON public.image_generations
  FOR EACH ROW EXECUTE FUNCTION public.set_updated_at();

DROP POLICY IF EXISTS generated_images_select_own ON storage.objects;
CREATE POLICY generated_images_select_own ON storage.objects
  FOR SELECT TO authenticated
  USING (bucket_id = 'generated-images' AND (storage.foldername(name))[1] = auth.uid()::text);

DROP POLICY IF EXISTS generated_images_delete_own ON storage.objects;
CREATE POLICY generated_images_delete_own ON storage.objects
  FOR DELETE TO authenticated
  USING (bucket_id = 'generated-images' AND (storage.foldername(name))[1] = auth.uid()::text);