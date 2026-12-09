-- Run after accounting_v4.sql on an isolated Postgres instance. All fixtures roll back.
BEGIN;
INSERT INTO otl_research.account VALUES ('00000000-0000-0000-0000-000000000001','pro',10);
INSERT INTO otl_research.model VALUES ('fixture','fixture',true,ARRAY['pro'],10);
DO $$
DECLARE a uuid:='00000000-0000-0000-0000-000000000001'; f text:=repeat('a',64);
BEGIN
 IF NOT otl_research.reserve(a,'r1','fixture',f,8) THEN RAISE EXCEPTION 'reserve failed'; END IF;
 IF otl_research.reserve(a,'r1','fixture',f,8) THEN RAISE EXCEPTION 'duplicate accepted'; END IF;
 BEGIN PERFORM otl_research.reserve(a,'r2','fixture',f,3); RAISE EXCEPTION 'quota test failed'; EXCEPTION WHEN raise_exception THEN IF SQLERRM<>'quota exceeded' THEN RAISE; END IF; END;
 IF NOT otl_research.claim(a,'r1') OR otl_research.claim(a,'r1') THEN RAISE EXCEPTION 'claim test failed'; END IF;
 IF NOT otl_research.mark_uncertain(a,'r1') THEN RAISE EXCEPTION 'uncertain test failed'; END IF;
 PERFORM otl_research.settle(a,'r1',2); PERFORM otl_research.settle(a,'r1',2);
 IF NOT otl_research.reserve(a,'r2','fixture',f,8) THEN RAISE EXCEPTION 'settlement test failed'; END IF;
 UPDATE otl_research.account SET plan='free' WHERE id=a;
 BEGIN PERFORM otl_research.reserve(a,'r3','fixture',f,1); RAISE EXCEPTION 'entitlement test failed'; EXCEPTION WHEN raise_exception THEN IF SQLERRM<>'denied' THEN RAISE; END IF; END;
END $$;
ROLLBACK;
