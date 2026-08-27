ALTER TABLE public.user_settings ALTER COLUMN ai_name SET DEFAULT 'ChatOTL';
UPDATE public.user_settings SET ai_name = 'ChatOTL' WHERE ai_name IN ('Unbound', 'Unbound AI', 'Unbound AI Studio');