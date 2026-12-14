import tempfile,unittest,pathlib,concurrent.futures,hashlib
from budget53 import Ledger,authorize_real_training
from review53 import validate_submission,validate_reviews,prepare,CATEGORIES,sha
class BudgetTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.p=pathlib.Path(self.tmp.name)/'ledger.db';self.l=Ledger(self.p,'a'*64)
    def tearDown(self):self.tmp.cleanup()
    def test_caps_and_persistence(self):
        for a in ('small-bytes','small-pairs','medium-bytes','medium-pairs'):
            t=self.l.reserve(a,6000,12288000,10800);self.l.finish(t,6000,12288000,10000)
        self.assertEqual(Ledger(self.p,'a'*64).snapshot()['primary_updates'],24000)
        self.assertEqual(self.l.snapshot()['positions'],49152000)
        self.assertEqual(self.l.snapshot()['reserved_cpu_seconds'],43200)
        with self.assertRaises(ValueError):self.l.reserve('small-bytes',1,1,1)
        with self.assertRaises(ValueError):Ledger(self.p,'b'*64)
    def test_arm_and_replay_caps(self):
        t=self.l.reserve('small-bytes',6000,100,1);self.l.finish(t,6000,100,1)
        with self.assertRaises(ValueError):self.l.reserve('small-bytes',1,1,1)
        t=self.l.reserve('small-bytes',1,2048,43199,'replay');self.l.finish(t,1,2048,1)
        self.assertEqual(self.l.snapshot()['primary_updates'],6000)
        with self.assertRaises(ValueError):self.l.reserve('small-pairs',1,1,1)
    def test_unresolved_and_abandon(self):
        t=self.l.reserve('small-bytes',10,20480,30)
        with self.assertRaises(ValueError):Ledger(self.p,'a'*64).reserve('small-pairs',1,1,1)
        self.l.abandon(t)
        self.assertEqual(self.l.snapshot()['primary_updates'],10)
        with self.assertRaises(ValueError):self.l.reserve('small-pairs',1,1,1)
    def test_violation_persists(self):
        t=self.l.reserve('small-bytes',1,100,1)
        with self.assertRaises(ValueError):self.l.finish(t,1,101,1)
        self.assertIsNotNone(Ledger(self.p,'a'*64).snapshot()['halted'])
    def test_stop(self):
        self.l.stop('leakage')
        with self.assertRaises(ValueError):self.l.reserve('medium-bytes',1,1,1)
    def test_plateau(self):
        t=self.l.reserve('small-bytes',1,10,1);self.l.finish(t,1,10,1)
        self.l.observe_validation('small-bytes',4.)
        self.l.observe_validation('small-bytes',3.999)
        self.assertTrue(self.l.observe_validation('small-bytes',3.998)['stop_arm'])
        with self.assertRaises(ValueError):self.l.reserve('small-bytes',1,1,1)
    def test_concurrent_reservations(self):
        def attempt(_):
            try:return Ledger(self.p,'a'*64).reserve('small-bytes',1,10,1)
            except ValueError:return None
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:results=list(ex.map(attempt,range(4)))
        self.assertEqual(sum(bool(x) for x in results),1)
    def test_authorization(self):
        with self.assertRaises(PermissionError):authorize_real_training({'approved':True})
class ReviewTests(unittest.TestCase):
    def fixtures(self):
        # Unit-test placeholders, not genuine human-authored evaluation.
        return [{'id':str(i),'category':CATEGORIES[i//50],'prompt':hashlib.sha256(str(i).encode()).hexdigest(),'author_id':'test-author','family':str(i),'rubric':'unit-test only','requires_ending':True,'origin':'human-authored-independent'} for i in range(300)]
    def test_empty_packet(self):
        with tempfile.TemporaryDirectory() as p:
            result=prepare(pathlib.Path(p)/'review');self.assertEqual(result['admitted'],0)
    def test_submission_not_approval(self):
        r=self.fixtures();self.assertEqual(validate_submission(r)['admitted'],0)
        r[1]['prompt']=r[0]['prompt']
        with self.assertRaises(ValueError):validate_submission(r)
    def test_reviews_binding(self):
        r=self.fixtures();reviews=[{'submission_sha256':sha(r),'id':x['id'],'reviewer_id':a,'approved':True,'reason':'unit-test only'} for x in r for a in ('test-a','test-b')]
        v=validate_reviews(r,reviews);self.assertEqual(v['review_records'],600);self.assertFalse(v['identity_verified']);self.assertEqual(v['admitted'],0)
        reviews[0]['submission_sha256']='wrong'
        with self.assertRaises(ValueError):validate_reviews(r,reviews)
    def test_no_self_review(self):
        r=self.fixtures()
        with self.assertRaises(ValueError):validate_reviews(r,[{'submission_sha256':sha(r),'id':'0','reviewer_id':'test-author','approved':True,'reason':'unit-test'}])
    def test_missing_reviews(self):
        with self.assertRaises(ValueError):validate_reviews(self.fixtures(),[])
if __name__=='__main__':unittest.main()
