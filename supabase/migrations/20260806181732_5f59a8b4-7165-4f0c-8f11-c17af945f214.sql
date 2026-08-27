ALTER TABLE public.conversations ALTER COLUMN model SET DEFAULT 'gpt-4o-mini';
ALTER TABLE public.user_settings ALTER COLUMN default_model SET DEFAULT 'gpt-4o-mini';