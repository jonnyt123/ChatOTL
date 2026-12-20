import unittest
import torch
from train102 import Residual,init,install,objective,flip_targets
from plan102 import LR
from select102 import choose,KEYS

class F102(unittest.TestCase):
    def evaluate(self,m,p):
        q=torch.tensor([p]).log_softmax(1)
        return q,m(q,torch.zeros(1,96),torch.zeros(2,3,24),torch.ones(2,3,dtype=torch.bool),q)
    def test_confidence_guard(self):
        m=Residual('control')
        p,y=self.evaluate(m,[-2.,.3,0.])
        self.assertTrue(torch.equal(p,y))
        m.pair[-1].bias.data.fill_(10.)
        p,y=self.evaluate(m,[-2.,.3,0.])
        self.assertEqual(y.argmax(1).item(),2)
        self.assertTrue(torch.equal(y,p[:,[0,2,1]]))
        for v in ([3.,.3,0.],[-2.,4.,0.],[-2.,1.,1.]):
            p,y=self.evaluate(m,v)
            self.assertTrue(torch.equal(p,y))

    def test_flip_targets(self):
        p=torch.tensor([[-2.,1.,0.],[-2.,1.,0.],[-2.,1.,0.],[3.,1.,0.],[-2.,0.,1.],[-2.,0.,1.]])
        y=torch.tensor([1,2,0,2,1,2])
        self.assertEqual(flip_targets(p,y).tolist(),[False,True,False,False,True,False])
        x=torch.zeros(6,requires_grad=True)
        for mode in ('control','neutral'):
            x.grad=None
            objective(x,y,p,x,p,mode).backward()
            self.assertLess(x.grad[1].item(),0)
            self.assertGreater(x.grad[0].item(),0)
            self.assertGreater(x.grad[2].item(),0)
            self.assertEqual(x.grad[3].item(),0)

    def test_effective_rate(self):
        m,opt=init('a','neutral')
        self.assertEqual(sum(p.numel() for p in m.parameters()),4865)
        self.assertAlmostEqual(float(m.pair[-1].bias),-1.0-__import__('math').log(2.0),places=6)
        for p in m.parameters():p.grad=torch.zeros_like(p)
        bias=m.pair[-1].bias
        before=bias.detach().clone()
        bias.grad.fill_(1.)
        install(m,opt,1)
        self.assertTrue(torch.allclose(bias-before,torch.full_like(bias,-LR),atol=2e-6,rtol=0))
        self.assertEqual(len(opt.state),4)

    def test_validation_only(self):
        panel=dict(labels='012',high='111',seeds={s:{'scores':{m:{'pred':'012'} for m in ('parent','control','neutral')}} for s in 'ab'})
        records={k:panel for k in KEYS}
        self.assertEqual(choose(records)['selected'],'parent')
        with self.assertRaises(ValueError):choose(dict(records,f102_test=panel))

class F102Calibration(unittest.TestCase):
    def test_cost_derived_thresholds(self):
        import math
        from plan102 import threshold
        self.assertAlmostEqual(threshold('control'),0.0)
        self.assertAlmostEqual(threshold('neutral'),-math.log(2.0))
    def test_mode_specific_initialization_and_lr(self):
        from train102 import init
        from plan102 import LR,threshold
        control,_=init('a','control')
        neutral,_=init('a','neutral')
        self.assertAlmostEqual(float(control.pair[-1].bias),threshold('control')-1.0,places=6)
        self.assertAlmostEqual(float(neutral.pair[-1].bias),threshold('neutral')-1.0,places=6)
        self.assertEqual(LR,.0012)
