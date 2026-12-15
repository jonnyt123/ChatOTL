import unittest
import copy
import torch
from verify77 import exact_control,ledger_check
import language77 as l
class Audit77(unittest.TestCase):
    def fixture(self):
        return dict(arm='context_control_a',step=5980,scope='old',model={'x':torch.ones(1)},optimizer={'x':torch.zeros(1)},rng=torch.tensor([1],dtype=torch.uint8))
    def test_scope_only_difference(self):
        a=self.fixture()
        b=copy.deepcopy(a);b['scope']='new'
        exact_control(b,a,a['arm'],5980,'new','old')
    def test_weight_drift(self):
        a=self.fixture()
        b=copy.deepcopy(a);b['scope']='new';b['model']['x'][0]=2
        with self.assertRaisesRegex(ValueError,'exact F76'):exact_control(b,a,a['arm'],5980,'new','old')
    def test_rng_drift(self):
        a=self.fixture()
        b=copy.deepcopy(a);b['scope']='new';b['rng'][0]=2
        with self.assertRaisesRegex(ValueError,'exact F76'):exact_control(b,a,a['arm'],5980,'new','old')
    def test_budget(self):
        rows=[dict(arm=a,primary_updates=5980,replay_updates=20,positions=12288000,status='complete',cpu=1.) for a in l.ARMS]
        ledger_check(rows)
        rows[0]['positions']+=2048
        with self.assertRaises(ValueError):ledger_check(rows)
