import unittest
import torch
import train86 as t


class Balance(unittest.TestCase):
    def test_control_and_conditional(self):
        x = torch.randn(16,3).log_softmax(1)
        y = torch.arange(16)%3
        base = t.objective(x,y,'control')
        self.assertEqual(base,torch.nn.functional.nll_loss(x,y))
        expected = base.clone()
        for i in range(10,14):
            if y[i]==0:
                expected -= (2400/3611-1)*x[i,0]/16
            else:
                expected -= (2400/1189-1)*torch.log(x[i,1:].exp().sum())/16
        torch.testing.assert_close(t.objective(x,y,'balanced'),expected)

    def test_gradient_isolation(self):
        logits = torch.zeros(16,3,requires_grad=True)
        x = logits.log_softmax(1)
        y = torch.arange(16)%3
        (t.objective(x,y,'balanced')-t.objective(x,y,'control')).backward()
        self.assertEqual(torch.count_nonzero(logits.grad[:10]),0)
        self.assertEqual(torch.count_nonzero(logits.grad[14:]),0)
        self.assertTrue((logits.grad[10:14,0]>0).all())
        torch.testing.assert_close(logits.grad[:,1],logits.grad[:,2])
