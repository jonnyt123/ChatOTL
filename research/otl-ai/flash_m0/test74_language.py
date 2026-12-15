import unittest
import torch
from torch.nn import functional as F
import language74 as l

class ReceptiveField(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
    def test_equal_parameters_and_rng(self):
        for a,b in ((l.ARMS[0],l.ARMS[1]),(l.ARMS[2],l.ARMS[3])):
            m,_=l.init(a)
            rng=torch.get_rng_state().clone()
            n,_=l.init(b)
            self.assertTrue(l.equal(m.state_dict(),n.state_dict()))
            self.assertTrue(torch.equal(rng,torch.get_rng_state()))
            self.assertEqual(sum(x.numel() for x in n.parameters()),329977)
    def test_actual_receptive_field(self):
        m,_=l.init(l.ARMS[1])
        with torch.no_grad():
            m.local.weight.fill_(1)
            m.local.bias.zero_()
        x=torch.zeros(1,m.local.in_channels,11)
        x[0,0,1]=1
        y=m.local(x)
        self.assertEqual(y[0,0,5].item(),0)
        self.assertEqual(y[0,32,5].item(),1)
        x.zero_()
        x[0,0,4]=1
        y=m.local(x)
        self.assertEqual(y[0,0,5].item(),1)
        self.assertEqual(y[0,32,5].item(),0)
    def test_contiguous_channels_exact(self):
        m,_=l.init(l.ARMS[0])
        n,_=l.init(l.ARMS[1])
        x=torch.randn(2,m.local.in_channels,11)
        torch.testing.assert_close(m.local(x)[:,:32],n.local(x)[:,:32],atol=2e-6,rtol=2e-6)
    def test_gradients_and_batch_parity(self):
        rows=[dict(a='a driver thanked a nurse',b='a nurse thanked a driver'),dict(a='a cat sits',b='a cat sleeps')]
        for arm in l.ARMS:
            m,_=l.init(arm)
            m.eval()
            x,_=l.batch(rows,True)
            pred=m(*x)[0]
            single=torch.cat([m(*l.batch([z],True)[0])[0] for z in rows])
            torch.testing.assert_close(pred,single,atol=2e-5,rtol=0)
            loss=pred.square().mean()+m(*x)[1].square().mean()
            loss.backward()
            self.assertTrue(all(w.grad is not None and torch.isfinite(w.grad).all() for w in m.parameters()))
    def test_budget(self):
        self.assertEqual(l.budget()['positions'],49152000)
        self.assertEqual(l.budget()['primary']+l.budget()['replay'],24000)
