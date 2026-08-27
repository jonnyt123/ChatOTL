-- Remove blanket PUBLIC/anon execute rights on every public function.
REVOKE ALL ON FUNCTION public.get_my_entitlements(text) FROM PUBLIC, anon;
REVOKE ALL ON FUNCTION public.plan_from_price(text) FROM PUBLIC, anon;
REVOKE ALL ON FUNCTION public.plan_message_limit(public.subscription_plan) FROM PUBLIC, anon;
REVOKE ALL ON FUNCTION public.claim_ownership() FROM PUBLIC, anon;
REVOKE ALL ON FUNCTION public.consume_ai_message(uuid, text) FROM PUBLIC, anon;
REVOKE ALL ON FUNCTION public.release_ai_message(uuid, timestamptz) FROM PUBLIC, anon;
REVOKE ALL ON FUNCTION public.effective_subscription(uuid, text) FROM PUBLIC, anon;
REVOKE ALL ON FUNCTION public.has_role(uuid, public.app_role) FROM PUBLIC, anon;
REVOKE ALL ON FUNCTION public.is_owner(uuid) FROM PUBLIC, anon;
REVOKE ALL ON FUNCTION public.handle_new_user() FROM PUBLIC, anon;
REVOKE ALL ON FUNCTION public.set_updated_at() FROM PUBLIC, anon;

-- has_role is not called by any client path; keep it for backend/admin use only.
REVOKE ALL ON FUNCTION public.has_role(uuid, public.app_role) FROM authenticated;

-- Explicitly grant only what signed-in users need.
GRANT EXECUTE ON FUNCTION public.get_my_entitlements(text) TO authenticated;
GRANT EXECUTE ON FUNCTION public.is_owner(uuid) TO authenticated;
GRANT EXECUTE ON FUNCTION public.claim_ownership() TO authenticated;

-- Backend/service access stays intact.
GRANT EXECUTE ON FUNCTION public.get_my_entitlements(text) TO service_role;
GRANT EXECUTE ON FUNCTION public.has_role(uuid, public.app_role) TO service_role;
GRANT EXECUTE ON FUNCTION public.is_owner(uuid) TO service_role;
GRANT EXECUTE ON FUNCTION public.consume_ai_message(uuid, text) TO service_role;
GRANT EXECUTE ON FUNCTION public.release_ai_message(uuid, timestamptz) TO service_role;
GRANT EXECUTE ON FUNCTION public.effective_subscription(uuid, text) TO service_role;
GRANT EXECUTE ON FUNCTION public.plan_from_price(text) TO service_role;
GRANT EXECUTE ON FUNCTION public.plan_message_limit(public.subscription_plan) TO service_role;