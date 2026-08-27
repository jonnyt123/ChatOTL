CREATE OR REPLACE FUNCTION public.plan_message_limit(_plan public.subscription_plan)
 RETURNS integer
 LANGUAGE sql
 IMMUTABLE
 SET search_path TO 'public'
AS $function$
  SELECT CASE _plan WHEN 'free' THEN 10 WHEN 'pro' THEN 1000 ELSE -1 END;
$function$;

REVOKE ALL ON FUNCTION public.plan_message_limit(public.subscription_plan) FROM PUBLIC;
GRANT EXECUTE ON FUNCTION public.plan_message_limit(public.subscription_plan) TO authenticated, service_role;