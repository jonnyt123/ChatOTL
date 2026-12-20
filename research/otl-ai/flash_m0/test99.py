import unittest
import torch
from train99 import Residual,init,install
from plan99 import LR
from select99 import choose,KEYS

class F99(unittest.TestCase):
    def inputs(self):
        base=torch.tensor([[0.,1.,.8]]).log_softmax(1)
        return base,torch.zeros(1,96),torch.zeros(2,3,24),torch.ones(2,3,dtype=torch.bool),base

    def test_class_routing_isolates_gradient(self):
        x=self.inputs()
        for mode in ('control','neutral'):
            m=Residual(mode)
            y=m(*x)
            self.assertEqual(y.argmax(1).item(),x[-1].argmax(1).item())
            y[0,0].backward()
            magnitudes=[e[-1].bias.grad.abs().sum().item() for e in m.experts]
            self.assertGreater(magnitudes[1],0)
            if mode=='neutral':
                self.assertEqual(magnitudes[0],0)
                self.assertEqual(magnitudes[2],0)
            else:
                self.assertTrue(all(v>0 for v in magnitudes))

    def test_strong_parent_unchanged(self):
        x=self.inputs()
        p=torch.tensor([[4.,0.,0.]]).log_softmax(1)
        m=Residual('neutral')
        for e in m.experts:
            e[-1].bias.data.fill_(100)
        self.assertTrue(torch.equal(m(*x[:-1],p),p))

    def test_effective_update_rate(self):
        m,opt=init('a','control')
        for p in m.parameters():
            p.grad=torch.zeros_like(p)
        bias=m.experts[0][-1].bias
        bias.grad.fill_(1.)
        install(m,opt,1)
        self.assertTrue(torch.allclose(bias,torch.full_like(bias,-LR),atol=1e-7,rtol=0))
        self.assertEqual(len(opt.state),12)
        self.assertEqual(opt.param_groups[0]['lr'],LR)

    def test_validation_only_selection(self):
        panel=dict(labels='012',high='111',seeds={s:{'scores':{m:{'pred':'012'} for m in ('parent','control','neutral')}} for s in 'ab'})
        data={k:panel for k in KEYS}
        self.assertEqual(choose(data)['selected'],'parent')
        with self.assertRaises(ValueError):choose({k:v for k,v in data.items() if k!='f99_validation'})
        with self.assertRaises(ValueError):choose(dict(data,f99_test=panel))
