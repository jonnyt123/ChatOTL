import pathlib,tempfile,unittest
import torch
from batch55 import init
from cache57 import Cache,decode
from ledger54 import Ledger54
from ledger57 import reserve_inference,authorize_real_training
class CacheTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2);self.m=init(256).eval()
    def test_chunked_prefix(self):
        x=torch.randint(5,261,(1,57),generator=torch.Generator().manual_seed(57))
        c=Cache(self.m);z=torch.cat([c.append(x[:,:11]),c.append(x[:,11:35]),c.append(x[:,35:])],1)
        torch.testing.assert_close(z,self.m(x),atol=1e-5,rtol=0)
        self.assertEqual(c.n,57)
    def test_single_token(self):
        x=torch.randint(5,261,(1,23),generator=torch.Generator().manual_seed(58))
        c=Cache(self.m);z=torch.cat([c.append(x[:,i:i+1]) for i in range(23)],1)
        torch.testing.assert_close(z,self.m(x),atol=1e-5,rtol=0)
    def test_overflow_atomic(self):
        c=Cache(self.m);c.append(torch.full((1,256),5))
        with self.assertRaises(ValueError):c.append(torch.tensor([[6]]))
        self.assertEqual(c.n,256)
    def test_invalid(self):
        c=Cache(self.m)
        for x in (torch.tensor([[0]]),torch.tensor([[261]]),torch.tensor([[5.]]),torch.tensor([[5],[6]]),torch.empty(1,0,dtype=torch.long)):
            with self.assertRaises(ValueError):c.append(x)
        self.assertEqual(c.n,0)
    def test_independent_sessions(self):
        a,b=Cache(self.m),Cache(self.m);a.append(torch.tensor([[5,6]]))
        x=torch.tensor([[7,8]]);torch.testing.assert_close(b.append(x),self.m(x),atol=1e-5,rtol=0)
        self.assertEqual(a.n,b.n)
    def test_decode(self):
        a,b=[decode(self.m,[1,2,5,6,3],16,k) for k in (False,True)]
        self.assertEqual(a['ids'],b['ids']);self.assertEqual(a['stop_reason'],b['stop_reason'])
    def test_cache_size(self):
        self.assertEqual(Cache(self.m).bytes,2*4*256*128*4)
class LedgerTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.p=pathlib.Path(self.tmp.name)/'ledger';self.l=Ledger54(self.p,'a'*64,'b'*64)
    def tearDown(self):self.tmp.cleanup()
    def test_existing_totals(self):
        t=self.l.reserve('small-bytes',1,20,10,kind='replay');self.l.finish(t,1,20,1)
        r=reserve_inference(self.l,60);self.l.finish(r,0,0,2)
        s=Ledger54(self.p,'a'*64,'b'*64).snapshot()
        self.assertEqual(s['reserved_positions'],20);self.assertEqual(s['reserved_cpu_seconds'],70);self.assertEqual(s['observed_cpu_seconds'],3)
    def test_pending(self):
        t=reserve_inference(self.l,60)
        with self.assertRaises(ValueError):reserve_inference(Ledger54(self.p,'a'*64,'b'*64),60)
        self.l.abandon(t)
        self.assertEqual(self.l.snapshot()['reserved_cpu_seconds'],60)
        with self.assertRaises(ValueError):reserve_inference(self.l,60)
    def test_cap(self):
        t=self.l.reserve('small-bytes',1,1,43200,kind='replay');self.l.finish(t,0,0,0)
        with self.assertRaises(ValueError):reserve_inference(self.l,60)
    def test_blocked(self):
        with self.assertRaises(PermissionError):authorize_real_training()
if __name__=='__main__':unittest.main()
