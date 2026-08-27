-- RLS policies are evaluated as the querying role, so any role whose policies
-- reference these helpers must be able to execute them. Both are STABLE
-- SECURITY DEFINER and return only a boolean, so this exposes no data.
GRANT EXECUTE ON FUNCTION public.is_owner(uuid) TO authenticated;
GRANT EXECUTE ON FUNCTION public.has_role(uuid, public.app_role) TO authenticated;