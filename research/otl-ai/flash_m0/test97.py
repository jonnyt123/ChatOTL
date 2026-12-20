import unittest
from types import SimpleNamespace
from plan97 import quarantine

class F97(unittest.TestCase):
    def test_quarantine(self):
        c=SimpleNamespace(keys=lambda r:set(r['keys']))
        row=dict(source='mnli',split='validation_matched',index=2,group='g',sentence_sha256=['a','b'])
        good=dict(source='mnli',split='train',index=2,group='h',keys=['c'])
        self.assertEqual(quarantine([good],[row],c),(1,1,2))
        for updates in [dict(keys=['a']),dict(group='g'),dict(split='validation_matched')]:
            with self.assertRaises(ValueError):quarantine([dict(good,**updates)],[row],c)

    def test_context_gradient(self):
        import torch
        from train97 import objective
        y=torch.tensor([0,1,2]*5+[1])
        teacher=torch.nn.functional.one_hot(y,3).float()*4
        teacher[10]=torch.tensor([0.,0.,4.])
        t=teacher.log_softmax(1)
        v=t.detach().clone().requires_grad_(True)
        clause=torch.randn(12,3,requires_grad=True)
        ct=torch.tensor([0,2]+[1]*4+[0,2]+[1]*4)
        grads=[]
        for mode in ('control','neutral'):
            loss=objective(v.log_softmax(1),y,t,t,clause.log_softmax(1),ct,mode)
            grads.append(torch.autograd.grad(loss,v,retain_graph=True)[0])
        delta=grads[1]-grads[0]
        self.assertTrue(torch.isfinite(delta).all())
        self.assertLess(delta[10,1].item(),0)
        self.assertEqual(delta[:10].abs().max().item(),0)
        self.assertEqual(delta[11:].abs().max().item(),0)
