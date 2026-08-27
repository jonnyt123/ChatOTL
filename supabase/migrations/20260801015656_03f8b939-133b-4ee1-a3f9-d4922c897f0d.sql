CREATE TYPE public.app_role AS ENUM ('owner', 'admin', 'user');

CREATE TABLE public.user_roles (
  id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  user_id uuid NOT NULL,
  role public.app_role NOT NULL,
  created_at timestamptz NOT NULL DEFAULT now(),
  UNIQUE (user_id, role)
);

GRANT SELECT ON public.user_roles TO authenticated;
GRANT ALL ON public.user_roles TO service_role;
ALTER TABLE public.user_roles ENABLE ROW LEVEL SECURITY;

CREATE OR REPLACE FUNCTION public.has_role(_user_id uuid, _role public.app_role)
RETURNS boolean
LANGUAGE sql
STABLE
SECURITY DEFINER
SET search_path = public
AS $$
  SELECT EXISTS (
    SELECT 1 FROM public.user_roles WHERE user_id = _user_id AND role = _role
  );
$$;

REVOKE ALL ON FUNCTION public.has_role(uuid, public.app_role) FROM PUBLIC, anon;
GRANT EXECUTE ON FUNCTION public.has_role(uuid, public.app_role) TO authenticated, service_role;

CREATE OR REPLACE FUNCTION public.is_owner(_user_id uuid)
RETURNS boolean
LANGUAGE sql
STABLE
SECURITY DEFINER
SET search_path = public
AS $$
  SELECT EXISTS (
    SELECT 1 FROM public.user_roles WHERE user_id = _user_id AND role = 'owner'
  );
$$;

REVOKE ALL ON FUNCTION public.is_owner(uuid) FROM PUBLIC, anon;
GRANT EXECUTE ON FUNCTION public.is_owner(uuid) TO authenticated, service_role;

CREATE POLICY roles_select_own ON public.user_roles
  FOR SELECT TO authenticated
  USING (auth.uid() = user_id OR public.is_owner(auth.uid()));

-- First signed-in caller becomes the owner; no-op once an owner exists.
CREATE OR REPLACE FUNCTION public.claim_ownership()
RETURNS boolean
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path = public
AS $$
DECLARE
  uid uuid := auth.uid();
BEGIN
  IF uid IS NULL THEN RETURN false; END IF;
  IF EXISTS (SELECT 1 FROM public.user_roles WHERE role = 'owner') THEN RETURN false; END IF;
  INSERT INTO public.user_roles (user_id, role) VALUES (uid, 'owner')
    ON CONFLICT (user_id, role) DO NOTHING;
  RETURN true;
END; $$;

REVOKE ALL ON FUNCTION public.claim_ownership() FROM PUBLIC, anon;
GRANT EXECUTE ON FUNCTION public.claim_ownership() TO authenticated;

CREATE TABLE public.error_logs (
  id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  user_id uuid,
  source text NOT NULL DEFAULT 'server',
  message text NOT NULL,
  detail text,
  status_code integer,
  path text,
  model text,
  metadata jsonb NOT NULL DEFAULT '{}'::jsonb,
  created_at timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX error_logs_created_at_idx ON public.error_logs (created_at DESC);

GRANT SELECT, DELETE ON public.error_logs TO authenticated;
GRANT ALL ON public.error_logs TO service_role;
ALTER TABLE public.error_logs ENABLE ROW LEVEL SECURITY;

CREATE POLICY error_logs_owner_select ON public.error_logs
  FOR SELECT TO authenticated USING (public.is_owner(auth.uid()));
CREATE POLICY error_logs_owner_delete ON public.error_logs
  FOR DELETE TO authenticated USING (public.is_owner(auth.uid()));

-- Owner-wide read access for the admin dashboard.
CREATE POLICY profiles_select_owner ON public.profiles
  FOR SELECT TO authenticated USING (public.is_owner(auth.uid()));
CREATE POLICY conversations_select_owner ON public.conversations
  FOR SELECT TO authenticated USING (public.is_owner(auth.uid()));
CREATE POLICY messages_select_owner ON public.messages
  FOR SELECT TO authenticated USING (public.is_owner(auth.uid()));
CREATE POLICY settings_select_owner ON public.user_settings
  FOR SELECT TO authenticated USING (public.is_owner(auth.uid()));
CREATE INDEX messages_created_at_idx ON public.messages (created_at DESC);