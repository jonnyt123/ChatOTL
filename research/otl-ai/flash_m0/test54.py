import hashlib,random,tempfile,pathlib,unittest
from hier54 import Hierarchical,fixture54
from account54 import histogram,extra_screen
from ledger54 import Ledger54,filehash,trusted_probe,authorize_real_training
class TokenTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows=[r for r in fixture54() if r['split']=='train'];cls.t=Hierarchical.fit(cls.rows)
    def test_roundtrip(self):
        for s in ('','é','你好 🌲','a\x00b','[EOS]','e\u0301','alpha beta gamma delta'*100):
            self.assertEqual(self.t.decode(self.t.encode(s)),s)
    def test_rank_oracle(self):
        rng=random.Random(54)
        for s in [''.join(rng.choices('alpha beta gamma 0123é🌲',k=rng.randrange(1,120))) for _ in range(300)]+[r[k] for r in self.rows for k in ('prompt','answer')]:
            expected=[5+b for b in s.encode()]
            for i,p in enumerate(self.t.merges):expected=self.t.apply(expected,p,261+i)
            self.assertEqual(self.t.encode(s),expected)
    def test_manifest(self):
        self.assertEqual(Hierarchical.restore(self.t.manifest()).manifest(),self.t.manifest())
        self.assertTrue(any(max(p)>=261 for p in self.t.merges))
        with self.assertRaises(ValueError):Hierarchical([(261,5)])
        with self.assertRaises(ValueError):self.t.decode([4])
    def test_fit_gate(self):
        with self.assertRaises(ValueError):Hierarchical.fit(fixture54())
        a=[dict(r) for r in self.rows];a[0]['prompt']='unapproved text'
        with self.assertRaises(ValueError):Hierarchical.fit(a)
    def test_histogram(self):
        d=histogram([100,256,257,512,513,1024,1025])
        self.assertEqual(d['fits'],{'256':2,'512':4,'1024':6})
        self.assertEqual(d['sum_positions'],3687)
    def test_extra_group(self):
        rows=[{'id':'a','source':'test','group':'g','prompt':'test [at] example [dot] org','answer':'reply'},
              {'id':'b','source':'test','group':'g','prompt':'other','answer':'reply'},
              {'id':'c','source':'test','group':'h','prompt':'garden','answer':'flower'}]
        kept,r=extra_screen(rows);self.assertEqual([x['id'] for x in kept],['c']);self.assertEqual(r['excluded'],2)
class LedgerTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.p=pathlib.Path(self.tmp.name)
        self.val=self.p/'val';self.val.write_text('validation fixture')
        self.ck=self.p/'ck';self.ck.write_text('checkpoint fixture')
        self.l=Ledger54(self.p/'db','a'*64,filehash(self.val))
    def tearDown(self):self.tmp.cleanup()
    def finish(self):
        t=self.l.reserve('small-bytes',1,100,10);self.l.finish(t,1,100,.2,self.ck);return t
    def test_checkpoint_binding(self):
        t=self.finish()
        with self.assertRaises(ValueError):self.l.reserve('small-bytes',1,100,1)
        self.ck.write_text('changed')
        with self.assertRaises(ValueError):self.l.observe(t,self.ck,self.val,4.)
        self.ck.write_text('checkpoint fixture');self.l.observe(t,self.ck,self.val,4.)
        with self.assertRaises(ValueError):self.l.observe(t,self.ck,self.val,4.)
    def test_repeated_checkpoint(self):
        t=self.finish();self.l.observe(t,self.ck,self.val,4.)
        t=self.finish()
        with self.assertRaises(ValueError):self.l.observe(t,self.ck,self.val,3.9)
    def test_validation_binding(self):
        t=self.finish();self.val.write_text('changed')
        with self.assertRaises(ValueError):self.l.observe(t,self.ck,self.val,4.)
    def test_plateau(self):
        for i,b in enumerate((4.,3.999,3.998)):
            self.ck.write_text(f'checkpoint fixture {i}')
            t=self.finish();r=self.l.observe(t,self.ck,self.val,b)
        self.assertTrue(r['stop_arm'])
        with self.assertRaises(ValueError):self.l.reserve('small-bytes',1,100,1)
    def test_crash(self):
        t=self.l.reserve('small-bytes',2,4096,10)
        l=Ledger54(self.p/'db','a'*64,filehash(self.val))
        with self.assertRaises(ValueError):l.reserve('small-pairs',1,100,1)
        l.abandon(t);self.assertEqual(l.snapshot()['primary_updates'],2)
        self.assertTrue(l.snapshot()['halted'])
    def test_cpu_and_caps(self):
        t=self.l.reserve('small-bytes',6000,12288000,43200)
        self.l.finish(t,6000,12288000,100,self.ck);self.l.observe(t,self.ck,self.val,4.)
        with self.assertRaises(ValueError):self.l.reserve('medium-bytes',1,100,1)
        self.assertEqual(self.l.snapshot()['observed_cpu_seconds'],100)
    def test_overrun(self):
        t=self.l.reserve('small-bytes',1,100,1)
        with self.assertRaises(ValueError):self.l.finish(t,1,100,2,self.ck)
        self.assertTrue(self.l.snapshot()['halted'])
    def test_real_gate(self):
        with self.assertRaises(PermissionError):authorize_real_training({'approved':True})
    def test_cpu_probe(self):
        r=trusted_probe(self.l);self.assertEqual(r['exit_code'],0);self.assertGreater(r['cpu_seconds'],0)
        r=trusted_probe(self.l,'limit');self.assertNotEqual(r['exit_code'],0);self.assertFalse(r['wall_timeout']);self.assertTrue(r['snapshot']['halted'])
if __name__=='__main__':unittest.main()
