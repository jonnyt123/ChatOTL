-- Rollback of the additive retrieval RPC. No tables or data are changed.
drop function if exists public.rank_document_chunks_v1(uuid[], text);
