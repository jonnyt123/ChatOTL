-- Standalone ChatOTL bootstrap: Lovable provisioned these buckets outside the
-- checked-in migration history. Make fresh Supabase deployments reproducible.
INSERT INTO storage.buckets (id, name, public)
VALUES
  ('chat-uploads', 'chat-uploads', false),
  ('knowledge-docs', 'knowledge-docs', false),
  ('generated-images', 'generated-images', false)
ON CONFLICT (id) DO UPDATE SET public = EXCLUDED.public;