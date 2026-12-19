import unittest
import torch
import train87 as t


class Objective(unittest.TestCase):
    def test_midpoint(self):
        x = torch.randn(16,3).log_softmax(1)
        y = torch.arange(16)%3
        mid = t.objective(x,y,'mild')
        torch.testing.assert_close(2*mid,t.original(x,y,'control')+t.original(x,y,'balanced'))
        torch.testing.assert_close(mid,t.objective(x,y,'guarded',x))

    def test_selective_gradient(self):
        y = torch.arange(16)%3
        old = torch.full((16,3),.1)
        old.scatter_(1,y[:,None],.8)
        old[2] = torch.tensor([.8,.1,.1])
        new = torch.full_like(old,1/3)
        new[3] = torch.tensor([.9,.05,.05])
        x = new.log().requires_grad_()
        (t.objective(x,y,'guarded',old.log())-t.objective(x,y,'mild')).backward()
        self.assertLess(x.grad[0,0].item(),0)
        torch.testing.assert_close(x.grad[0,0],2*x.grad[1,1])
        torch.testing.assert_close(x.grad[2:4],torch.zeros_like(x.grad[2:4]))

    def test_reject_trainable_parent(self):
        x = torch.zeros(16,3,requires_grad=True)
        with self.assertRaisesRegex(ValueError,'frozen parent'):
            t.objective(x,torch.arange(16)%3,'guarded',x)
