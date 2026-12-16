import copy
import unittest
import torch
from verify78 import compare_state,gate,ledger_check
import language78 as l

class Audit78(unittest.TestCase):
    def fixture(self):
        return dict(arm='context_control_a',step=5980,scope='old',model={'x':torch.ones(1)},
                    optimizer={'state':{0:{'step':torch.tensor(5980.),'exp_avg':torch.zeros(1),'exp_avg_sq':torch.zeros(1)}}},
                    rng=torch.tensor([1],dtype=torch.uint8))
    def test_scope_only(self):
        a=self.fixture(); b=copy.deepcopy(a); b['scope']='new'
        self.assertTrue(compare_state(b,a,a['arm'],5980,'new','old')['exact'])
    def test_detect_weight(self):
        a=self.fixture(); b=copy.deepcopy(a); b['scope']='new'; b['model']['x'][0]=2
        z=compare_state(b,a,a['arm'],5980,'new','old')
        self.assertFalse(z['exact']); self.assertEqual(z['model']['x']['max_abs_delta'],1.)
    def test_detect_optimizer_and_rng(self):
        a=self.fixture(); b=copy.deepcopy(a); b['scope']='new'; b['rng'][0]=2
        b['optimizer']['state'][0]['exp_avg'][0]=1
        z=compare_state(b,a,a['arm'],5980,'new','old')
        self.assertFalse(z['fields']['optimizer']); self.assertFalse(z['fields']['rng'])
    def gate_fixture(self):
        return dict(control_reproduction=True,controls={arm:dict(exact_resume=True,exact_final=True,exact_optimizer=True,
                    exact_rng=True,exact_predictions=True,exact_recorded_evaluation=True) for arm in ('context_control_a','context_control_b')},
                    optimizer_updates=0,training_admission=0,final_evaluation_admission=0,promotion=False)
    def test_gate_accepts_exact(self):
        gate(self.gate_fixture())
    def test_gate_rejects_drift_even_if_integrity_passes(self):
        z=self.gate_fixture(); z['controls']['context_control_b']['exact_optimizer']=False
        with self.assertRaisesRegex(ValueError,'exact F76'):gate(z)
    def test_budget(self):
        rows=[dict(arm=a,primary_updates=5980,replay_updates=20,positions=12288000,status='complete',cpu=1.) for a in l.ARMS]
        ledger_check(rows); rows[0]['positions']+=2048
        with self.assertRaises(ValueError):ledger_check(rows)
