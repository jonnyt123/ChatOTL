import unittest
import torch
from train100 import Residual,init,install
from plan100 import LR
from select100 import choose,KEYS

class F100(unittest.TestCase):
    def test_entailment_invariant(self):
        torch.manual_seed(11)
        p=torch.randn(128,3).log_softmax(1)
        for mode in ('control','neutral'):
            m=Residual(mode)
            for force in (-100.,100.):
                m.pair[-1].bias.data.fill_(force)
                for row in p:
                    q=row.reshape(1,3)
                    y=m(q,torch.zeros(1,96),torch.zeros(2,3,24),torch.ones(2,3,dtype=torch.bool),q)
                    self.assertEqual(y.argmax(1).item()==0,q.argmax(1).item()==0)
                    if q.argmax(1).item()==0:self.assertTrue(torch.equal(y,q))

    def test_pair_can_flip(self):
        p=torch.tensor([[-2.,.1,0.]]).log_softmax(1)
        m=Residual('control')
        m.pair[-1].bias.data.fill_(-2.)
        y=m(p,torch.zeros(1,96),torch.zeros(2,3,24),torch.ones(2,3,dtype=torch.bool),p)
        self.assertEqual(y.argmax(1).item(),2)

    def test_effective_rate(self):
        m,opt=init('a','control')
        self.assertEqual(sum(p.numel() for p in m.parameters()),4865)
        for p in m.parameters():p.grad=torch.zeros_like(p)
        b=m.pair[-1].bias
        b.grad.fill_(1.)
        install(m,opt,1)
        self.assertTrue(torch.allclose(b,torch.full_like(b,-LR),atol=1e-7,rtol=0))
        self.assertEqual(len(opt.state),4)

    def test_validation_only(self):
        panel=dict(labels='012',high='111',seeds={s:{'scores':{m:{'pred':'012'} for m in ('parent','control','neutral')}} for s in 'ab'})
        records={k:panel for k in KEYS}
        self.assertEqual(choose(records)['selected'],'parent')
        with self.assertRaises(ValueError):choose(dict(records,f100_test=panel))

class F100Pooling(unittest.TestCase):
    def test_direct_guard_does_not_imply_pooled_guard(self):
        from score100 import pool,entailment_flips
        parent=torch.tensor([[2.,0.,1.],[0.,0.,3.]])
        corrected=torch.tensor([[2.,0.,1.],[0.,2.,3.]])
        self.assertEqual(entailment_flips(parent,corrected),0)
        z=pool(torch.stack((parent,parent,corrected,corrected)),1)
        self.assertEqual(entailment_flips(z[1],z[2]),1)
