-- Enforce the same 15 MiB maximum as the ChatOTL upload UI/API.
-- Authenticated users upload directly to this private bucket; limiting it
-- here prevents bypassing the client-side size check through Storage APIs.
-- This migration was applied to standalone project hajxcajifomaeiojidah
-- on 2026-10-14 using the Supabase migration service.

DO $$
BEGIN
  IF NOT EXISTS (SELECT 1 FROM storage.buckets WHERE id = 'chatotl-files') THEN
    RAISE EXCEPTION 'Required private chatotl-files bucket is missing';
  END IF;
END $$;

UPDATE storage.buckets
SET file_size_limit = 15728640
WHERE id = 'chatotl-files';
