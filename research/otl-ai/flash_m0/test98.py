import unittest
import torch
from train98 import objective
from select98 import choose,KEYS

class F98(unittest.TestCase):
    def test_symmetric_gradients(self):
        y=torch.tensor([0,1,2]*5+[1])
        teacher=torch.nn.functional.one_hot(y,3).float()*4
        teacher[7]=torch.tensor([0.,0.,4.])
        teacher[8]=torch.tensor([0.,4.,0.])
        t=teacher.log_softmax(1)
        v=t.detach().clone().requires_grad_(True)
        ct=torch.tensor([0,2]+[1]*4+[0,2]+[1]*4)
        c=torch.zeros(12,3).log_softmax(1)
        grads=[]
        for mode in ('control','neutral'):
            loss=objective(v.log_softmax(1),y,t,t,c,ct,mode,c)
            self.assertTrue(torch.isfinite(loss))
            grads.append(torch.autograd.grad(loss,v,retain_graph=True)[0])
        delta=grads[1]-grads[0]
        self.assertLess(delta[7,1].item(),0)
        self.assertLess(delta[8,2].item(),0)
        self.assertEqual(delta[:7].abs().max().item(),0)
        self.assertEqual(delta[9:].abs().max().item(),0)

    def test_selection_fresh_required(self):
        panel=dict(labels='012',high='111',seeds={s:{'scores':{m:{'pred':'012'} for m in ('parent','control','neutral')}} for s in 'ab'})
        data={k:panel for k in KEYS}
        self.assertEqual(choose(data)['selected'],'parent')
        with self.assertRaises(ValueError):
            choose({k:v for k,v in data.items() if k!='f98_validation'})
        with self.assertRaises(ValueError):
            choose(dict(data,f98_test=panel))
