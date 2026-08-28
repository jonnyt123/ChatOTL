-- Fresh standalone compatibility layer.
-- The historical ChatOTL migrations intentionally preserve the richer Lovable-era
-- schema. The standalone Next.js routes use a simpler single-subscription model,
-- a durable Context Fusion packet, and a newer BFL image-generation record shape.
-- This migration runs only on the fresh standalone database before feature_port.

-- -----------------------------------------------------------------------------
-- Subscriptions: one row per user for Stripe checkout/webhook upserts.
-- -----------------------------------------------------------------------------
DROP INDEX IF EXISTS public.subscriptions_free_row_key;

ALTER TABLE public.subscriptions
  ALTER COLUMN environment SET DEFAULT 'live';

CREATE UNIQUE INDEX IF NOT EXISTS subscriptions_user_id_unique
  ON public.subscriptions (user_id);

CREATE UNIQUE INDEX IF NOT EXISTS subscriptions_stripe_customer_id_unique
  ON public.subscriptions (stripe_customer_id)
  WHERE stripe_customer_id IS NOT NULL;

-- New standalone accounts get one live subscription row instead of the old
-- sandbox + live pair. Preserve the existing disposable-email guard and profile
-- bootstrap behavior from the historical migration chain.
CREATE OR REPLACE FUNCTION public.handle_new_user()
RETURNS trigger
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path = public
AS $$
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
  VALUES (
    NEW.id,
    NEW.email,
    COALESCE(NEW.raw_user_meta_data->>'display_name', split_part(NEW.email, '@', 1))
  )
  ON CONFLICT (id) DO NOTHING;

  INSERT INTO public.user_settings (user_id)
  VALUES (NEW.id)
  ON CONFLICT (user_id) DO NOTHING;

  INSERT INTO public.subscriptions (user_id, plan, status, environment)
  VALUES (NEW.id, 'free', 'active', 'live')
  ON CONFLICT (user_id) DO NOTHING;

  RETURN NEW;
END;
$$;

REVOKE ALL ON FUNCTION public.handle_new_user() FROM PUBLIC, anon, authenticated;

-- -----------------------------------------------------------------------------
-- Context Fusion: retain the richer provenance schema while adding the durable
-- packet consumed by the standalone API route.
-- -----------------------------------------------------------------------------
ALTER TABLE public.context_fusions
  ADD COLUMN IF NOT EXISTS context_text text;

UPDATE public.context_fusions
SET context_text = ''
WHERE context_text IS NULL;

ALTER TABLE public.context_fusions
  ALTER COLUMN context_text SET NOT NULL,
  ALTER COLUMN conversation_id SET NOT NULL;

CREATE UNIQUE INDEX IF NOT EXISTS context_fusions_conversation_id_unique
  ON public.context_fusions (conversation_id);

-- -----------------------------------------------------------------------------
-- Image generation: preserve legacy metadata, but accept the exact record shape
-- written/read by app/api/images/route.ts, including the standalone `ready`
-- terminal status.
-- -----------------------------------------------------------------------------
DROP INDEX IF EXISTS public.image_generations_status_idx;

ALTER TABLE public.image_generations
  ALTER COLUMN status DROP DEFAULT,
  ALTER COLUMN status TYPE text USING status::text,
  ALTER COLUMN status SET DEFAULT 'pending',
  ALTER COLUMN prompt DROP NOT NULL;

ALTER TABLE public.image_generations
  ADD COLUMN IF NOT EXISTS user_message_id uuid REFERENCES public.messages(id) ON DELETE SET NULL,
  ADD COLUMN IF NOT EXISTS assistant_message_id uuid REFERENCES public.messages(id) ON DELETE SET NULL,
  ADD COLUMN IF NOT EXISTS original_prompt text,
  ADD COLUMN IF NOT EXISTS generation_prompt text,
  ADD COLUMN IF NOT EXISTS provider_request_id text,
  ADD COLUMN IF NOT EXISTS provider_polling_url text,
  ADD COLUMN IF NOT EXISTS output_mime_type text,
  ADD COLUMN IF NOT EXISTS error_code text,
  ADD COLUMN IF NOT EXISTS started_at timestamptz;

UPDATE public.image_generations
SET
  original_prompt = COALESCE(original_prompt, prompt, ''),
  generation_prompt = COALESCE(generation_prompt, prompt, '');

ALTER TABLE public.image_generations
  ALTER COLUMN original_prompt SET NOT NULL,
  ALTER COLUMN generation_prompt SET NOT NULL;

ALTER TABLE public.image_generations
  DROP CONSTRAINT IF EXISTS image_generations_status_check;

ALTER TABLE public.image_generations
  ADD CONSTRAINT image_generations_status_check
  CHECK (status IN ('pending','processing','ready','succeeded','failed','moderated','canceled'));

CREATE INDEX IF NOT EXISTS image_generations_status_idx
  ON public.image_generations (status)
  WHERE status IN ('pending','processing');
