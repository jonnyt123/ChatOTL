import unittest
import torch
import train85 as t


class Conditional(unittest.TestCase):
    def test_no_negative(self):
        scores = torch.randn(16,3).log_softmax(1)
        labels = torch.ones(16,dtype=torch.long)
        labels[10:14] = 0
        self.assertEqual(*(t.objective(scores,labels,m) for m in t.MODES))

    def test_gradient_scope(self):
        logp = torch.zeros(16,3,requires_grad=True)
        labels = torch.ones(16,dtype=torch.long)
        labels[10:14] = torch.tensor([0,1,2,0])
        (t.objective(logp,labels,'contrast')-t.objective(logp,labels,'control')).backward()
        expected = torch.zeros_like(logp)
        expected[11,1:] = torch.tensor([-.025,.025])
        expected[12,1:] = -expected[11,1:]
        torch.testing.assert_close(logp.grad,expected)

    def test_limits(self):
        self.assertEqual(len(t.SEEDS)*len(t.MODES)*(t.STEPS+t.REPLAY)*4096,19791872)
