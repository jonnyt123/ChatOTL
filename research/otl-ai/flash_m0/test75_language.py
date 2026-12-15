import unittest
import torch
import language75 as l

class ContextualAlignment(unittest.TestCase):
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

    def test_exact_anchor_padding_and_null(self):
        h=torch.tensor([[[1.,0.],[0.,1.],[100.,100.]],[[1.,0.],[0.,1.],[100.,100.]]])
        prob=h.softmax(-1)
        ids=torch.tensor([[1,2,0],[1,3,0]])
        align=torch.tensor([[0,-1,-1],[0,-1,-1]])
        a,b=l.partners(h,prob,ids,align)
        self.assertTrue(torch.equal(a[:,0],h[:,0]))
        self.assertTrue(torch.equal(b[:,0],prob[:,0]))
        self.assertEqual(a[:,2].abs().sum().item(),0)
        self.assertTrue((a[:,1,1]>a[:,1,0]).all())
        self.assertTrue((a[:,1,1]<1).all())
        changed=h.clone()
        changed[:,2]=100000.
        c,d=l.partners(changed,changed.softmax(-1),ids,align)
        torch.testing.assert_close(a,c)
        torch.testing.assert_close(b,d)

    def test_soft_gradients(self):
        h=torch.randn(2,4,8,requires_grad=True)
        a,b=l.partners(h,h.softmax(-1),torch.ones(2,4,dtype=torch.long),torch.full((2,4),-1))
        (a.square().sum()+b.square().sum()).backward()
        self.assertTrue(torch.isfinite(h.grad).all())
        self.assertGreater(h.grad.abs().sum().item(),0.)

    def test_batch_parity_and_all_parameter_gradients(self):
        rows=[dict(a='a driver thanked a nurse',b='a nurse thanked a driver'),dict(a='a cat sits',b='a kitten sleeps')]
        for arm in l.ARMS:
            m,_=l.init(arm)
            m.eval()
            x,_=l.batch(rows,True)
            n,s,_=m(*x)
            single=torch.cat([m(*l.batch([z],True)[0])[0] for z in rows])
            torch.testing.assert_close(n,single,atol=2e-5,rtol=0)
            (n.square().mean()+s.square().mean()).backward()
            self.assertTrue(all(w.grad is not None and torch.isfinite(w.grad).all() for w in m.parameters()))

    def test_budget(self):
        self.assertEqual(l.budget()['positions'],49152000)
        self.assertEqual(l.budget()['primary']+l.budget()['replay'],24000)
