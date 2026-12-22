-- Keep RLS predicates statement-stable and remove overlapping permissive policies
-- without widening owner write access. No rows or grants are changed.

-- Merge owner read access into the existing per-user SELECT policy. The owner
-- helper is evaluated as an initplan instead of once per candidate row.
ALTER POLICY ai_inference_log_select_own ON public.ai_inference_log
  USING ((SELECT auth.uid()) = user_id OR (SELECT private.is_owner((SELECT auth.uid()))));
DROP POLICY ai_inference_log_select_owner ON public.ai_inference_log;

ALTER POLICY ai_usage_select_own ON public.ai_usage
  USING ((SELECT auth.uid()) = user_id OR (SELECT private.is_owner((SELECT auth.uid()))));
DROP POLICY ai_usage_select_owner ON public.ai_usage;

ALTER POLICY ai_usage_events_select_own ON public.ai_usage_events
  USING ((SELECT auth.uid()) = user_id OR (SELECT private.is_owner((SELECT auth.uid()))));
DROP POLICY ai_usage_events_select_owner ON public.ai_usage_events;

ALTER POLICY profiles_select_own ON public.profiles
  USING ((SELECT auth.uid()) = id OR (SELECT private.is_owner((SELECT auth.uid()))));
DROP POLICY profiles_select_owner ON public.profiles;

ALTER POLICY subscriptions_select_own ON public.subscriptions
  USING ((SELECT auth.uid()) = user_id OR (SELECT private.is_owner((SELECT auth.uid()))));
DROP POLICY subscriptions_select_owner ON public.subscriptions;

ALTER POLICY settings_select_own ON public.user_settings
  USING ((SELECT auth.uid()) = user_id OR (SELECT private.is_owner((SELECT auth.uid()))));
DROP POLICY settings_select_owner ON public.user_settings;

-- The public policies already cover authenticated requests. Remove the exact
-- duplicate authenticated policies; anonymous requests still fail auth.uid()
-- ownership checks and no anonymous data access is introduced.
DROP POLICY "own fusion sources" ON public.context_fusion_sources;
DROP POLICY "own fusions" ON public.context_fusions;

-- The previous ALL + SELECT-owner combination accidentally made policy
-- composition harder to reason about. Split user CRUD into explicit actions,
-- and retain owner access only in SELECT. This preserves the prior semantics:
-- owners can read all rows but cannot write another user's rows.
DROP POLICY conversations_all_own ON public.conversations;
DROP POLICY conversations_select_owner ON public.conversations;
CREATE POLICY conversations_select_access ON public.conversations
  FOR SELECT TO authenticated
  USING ((SELECT auth.uid()) = user_id OR (SELECT private.is_owner((SELECT auth.uid()))));
CREATE POLICY conversations_insert_own ON public.conversations
  FOR INSERT TO authenticated
  WITH CHECK ((SELECT auth.uid()) = user_id);
CREATE POLICY conversations_update_own ON public.conversations
  FOR UPDATE TO authenticated
  USING ((SELECT auth.uid()) = user_id)
  WITH CHECK ((SELECT auth.uid()) = user_id);
CREATE POLICY conversations_delete_own ON public.conversations
  FOR DELETE TO authenticated
  USING ((SELECT auth.uid()) = user_id);

DROP POLICY messages_all_own ON public.messages;
DROP POLICY messages_select_owner ON public.messages;
CREATE POLICY messages_select_access ON public.messages
  FOR SELECT TO authenticated
  USING ((SELECT auth.uid()) = user_id OR (SELECT private.is_owner((SELECT auth.uid()))));
CREATE POLICY messages_insert_own ON public.messages
  FOR INSERT TO authenticated
  WITH CHECK ((SELECT auth.uid()) = user_id);
CREATE POLICY messages_update_own ON public.messages
  FOR UPDATE TO authenticated
  USING ((SELECT auth.uid()) = user_id)
  WITH CHECK ((SELECT auth.uid()) = user_id);
CREATE POLICY messages_delete_own ON public.messages
  FOR DELETE TO authenticated
  USING ((SELECT auth.uid()) = user_id);

DROP POLICY prompt_presets_all_own ON public.prompt_presets;
DROP POLICY prompt_presets_select_owner ON public.prompt_presets;
CREATE POLICY prompt_presets_select_access ON public.prompt_presets
  FOR SELECT TO authenticated
  USING ((SELECT auth.uid()) = user_id OR (SELECT private.is_owner((SELECT auth.uid()))));
CREATE POLICY prompt_presets_insert_own ON public.prompt_presets
  FOR INSERT TO authenticated
  WITH CHECK ((SELECT auth.uid()) = user_id);
CREATE POLICY prompt_presets_update_own ON public.prompt_presets
  FOR UPDATE TO authenticated
  USING ((SELECT auth.uid()) = user_id)
  WITH CHECK ((SELECT auth.uid()) = user_id);
CREATE POLICY prompt_presets_delete_own ON public.prompt_presets
  FOR DELETE TO authenticated
  USING ((SELECT auth.uid()) = user_id);

-- Apply Supabase's initplan pattern to every remaining public-schema policy
-- that still invokes auth.uid() directly. Also cache the stable owner helper
-- once per statement. Existing scalar subqueries are left untouched.
DO $rls_initplan$
DECLARE
  policy_row record;
  next_qual text;
  next_check text;
  alter_sql text;
BEGIN
  FOR policy_row IN
    SELECT schemaname, tablename, policyname, qual, with_check
    FROM pg_policies
    WHERE schemaname = 'public'
  LOOP
    next_qual := policy_row.qual;
    next_check := policy_row.with_check;

    IF next_qual IS NOT NULL
       AND position('select auth.uid()' in lower(next_qual)) = 0 THEN
      next_qual := replace(next_qual, 'auth.uid()', '(select auth.uid())');
      next_qual := replace(
        next_qual,
        'private.is_owner((select auth.uid()))',
        '(select private.is_owner((select auth.uid())))'
      );
    END IF;

    IF next_check IS NOT NULL
       AND position('select auth.uid()' in lower(next_check)) = 0 THEN
      next_check := replace(next_check, 'auth.uid()', '(select auth.uid())');
      next_check := replace(
        next_check,
        'private.is_owner((select auth.uid()))',
        '(select private.is_owner((select auth.uid())))'
      );
    END IF;

    IF next_qual IS DISTINCT FROM policy_row.qual
       OR next_check IS DISTINCT FROM policy_row.with_check THEN
      alter_sql := format(
        'ALTER POLICY %I ON %I.%I',
        policy_row.policyname,
        policy_row.schemaname,
        policy_row.tablename
      );
      IF next_qual IS NOT NULL THEN
        alter_sql := alter_sql || format(' USING (%s)', next_qual);
      END IF;
      IF next_check IS NOT NULL THEN
        alter_sql := alter_sql || format(' WITH CHECK (%s)', next_check);
      END IF;
      EXECUTE alter_sql;
    END IF;
  END LOOP;
END;
$rls_initplan$;

-- This is the only currently populated unindexed FK identified by the live
-- audit (four rows). The existing partial "open run" index does not cover
-- completed/review runs, so a full workspace lookup index is warranted.
CREATE INDEX IF NOT EXISTS project_workspace_runs_workspace_id_idx
  ON public.project_workspace_runs (workspace_id);
