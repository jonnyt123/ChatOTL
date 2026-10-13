-- ChatOTL production applied migration 20261013054239.
-- The chat API invokes this SECURITY DEFINER RPC under an authenticated user
-- session; anonymous users must never be allowed to execute it.
REVOKE EXECUTE ON FUNCTION public.consume_message_quota() FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION public.consume_message_quota() FROM anon;
GRANT EXECUTE ON FUNCTION public.consume_message_quota() TO authenticated;
GRANT EXECUTE ON FUNCTION public.consume_message_quota() TO service_role;
