import copy
import unittest
from compare76_preflight import compare,KEYS
class NumericalGate(unittest.TestCase):
    def fixture(self):
        return dict(controlled=True,results={s:{k:'a'*64 for k in KEYS} for s in ('73031','73067')},
                    optimizer_updates=0,training_admission=0,promotion=False,
                    environment=dict(mkldnn=False,aten='default',mkl='COMPATIBLE',threads=1,interop=1))
    def test_equal(self):
        a=self.fixture()
        self.assertTrue(compare(a,copy.deepcopy(a))['matches'])
    def test_gradient_drift(self):
        a=self.fixture()
        b=copy.deepcopy(a)
        b['results']['73067']['gradients']='b'*64
        self.assertEqual(compare(a,b)['differences']['73067'],['gradients'])
        self.assertFalse(compare(a,b)['matches'])
    def test_runtime_rejection(self):
        a=self.fixture()
        b=copy.deepcopy(a)
        b['environment']['mkldnn']=True
        with self.assertRaises(ValueError):compare(a,b)
    def test_no_optimizer_updates(self):
        a=self.fixture()
        b=copy.deepcopy(a)
        b['optimizer_updates']=1
        with self.assertRaises(ValueError):compare(a,b)
