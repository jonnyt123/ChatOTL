-- Research-only standalone Postgres schema. Apply to disposable DB, never live Supabase.
BEGIN;
CREATE SCHEMA otl_research;
REVOKE ALL ON SCHEMA otl_research FROM PUBLIC;
CREATE TABLE otl_research.account (id uuid PRIMARY KEY, plan text NOT NULL, monthly_limit bigint NOT NULL CHECK(monthly_limit>=0));
CREATE TABLE otl_research.model (id text PRIMARY KEY, provider_model text NOT NULL, approved boolean NOT NULL DEFAULT false, plans text[] NOT NULL, max_tokens bigint NOT NULL CHECK(max_tokens>0));
CREATE TABLE otl_research.request (account uuid REFERENCES otl_research.account(id), id text NOT NULL, model text REFERENCES otl_research.model(id), fingerprint text NOT NULL, period date NOT NULL, reserved bigint NOT NULL CHECK(reserved>0), actual bigint CHECK(actual BETWEEN 0 AND reserved), state text NOT NULL CHECK(state IN ('reserved','dispatched','uncertain','settled')), PRIMARY KEY(account,id), CHECK((state='settled')=(actual IS NOT NULL)));
CREATE FUNCTION otl_research.reserve(a uuid,r text,m text,f text,t bigint) RETURNS boolean LANGUAGE plpgsql SET search_path=pg_catalog,otl_research AS $$
DECLARE acct otl_research.account%ROWTYPE; mdl otl_research.model%ROWTYPE; prev otl_research.request%ROWTYPE; mon date := date_trunc('month',now() AT TIME ZONE 'UTC')::date; used numeric;
BEGIN
 SELECT * INTO STRICT acct FROM otl_research.account WHERE id=a FOR UPDATE;
 SELECT * INTO STRICT mdl FROM otl_research.model WHERE id=m FOR SHARE;
 IF NOT mdl.approved OR (acct.plan=ANY(mdl.plans)) IS NOT TRUE OR t IS NULL OR t<=0 OR t>mdl.max_tokens OR r IS NULL OR length(r) NOT BETWEEN 1 AND 128 OR f IS NULL OR f !~ '^[0-9a-f]{64}$' THEN RAISE EXCEPTION 'denied'; END IF;
 SELECT * INTO prev FROM otl_research.request WHERE account=a AND id=r;
 IF FOUND THEN IF prev.model<>m OR prev.fingerprint<>f OR prev.reserved<>t THEN RAISE EXCEPTION 'idempotency conflict'; END IF; RETURN false; END IF;
 SELECT coalesce(sum(coalesce(actual,reserved)),0) INTO used FROM otl_research.request WHERE account=a AND period=mon;
 IF used+t>acct.monthly_limit THEN RAISE EXCEPTION 'quota exceeded'; END IF;
 INSERT INTO otl_research.request VALUES(a,r,m,f,mon,t,NULL,'reserved'); RETURN true;
END $$;
-- Atomic claim before I/O; never re-dispatch an ambiguous request.
CREATE FUNCTION otl_research.claim(a uuid,r text) RETURNS boolean LANGUAGE plpgsql SET search_path=pg_catalog,otl_research AS $$
DECLARE acct otl_research.account%ROWTYPE; mdl otl_research.model%ROWTYPE; req otl_research.request%ROWTYPE;
BEGIN
 SELECT * INTO STRICT acct FROM otl_research.account WHERE id=a FOR UPDATE;
 SELECT * INTO req FROM otl_research.request WHERE account=a AND id=r FOR UPDATE;
 IF NOT FOUND OR req.state<>'reserved' THEN RETURN false; END IF;
 SELECT * INTO STRICT mdl FROM otl_research.model WHERE id=req.model FOR SHARE;
 IF NOT mdl.approved OR (acct.plan=ANY(mdl.plans)) IS NOT TRUE OR req.reserved>mdl.max_tokens THEN RAISE EXCEPTION 'denied'; END IF;
 UPDATE otl_research.request SET state='dispatched' WHERE account=a AND id=r; RETURN true;
END $$;
CREATE FUNCTION otl_research.mark_uncertain(a uuid,r text) RETURNS boolean LANGUAGE plpgsql SET search_path=pg_catalog,otl_research AS $$
BEGIN UPDATE otl_research.request SET state='uncertain' WHERE account=a AND id=r AND state='dispatched'; RETURN FOUND; END $$;
CREATE FUNCTION otl_research.settle(a uuid,r text,t bigint) RETURNS void LANGUAGE plpgsql SET search_path=pg_catalog,otl_research AS $$
DECLARE prev otl_research.request%ROWTYPE;
BEGIN
 PERFORM 1 FROM otl_research.account WHERE id=a FOR UPDATE;
 SELECT * INTO STRICT prev FROM otl_research.request WHERE account=a AND id=r FOR UPDATE;
 IF t IS NULL OR t<0 OR t>prev.reserved OR prev.state='reserved' OR (prev.actual IS NOT NULL AND prev.actual<>t) THEN RAISE EXCEPTION 'invalid settlement'; END IF;
 UPDATE otl_research.request SET actual=t,state='settled' WHERE account=a AND id=r;
END $$;
REVOKE ALL ON ALL TABLES IN SCHEMA otl_research FROM PUBLIC;
REVOKE ALL ON ALL FUNCTIONS IN SCHEMA otl_research FROM PUBLIC;
COMMIT;
