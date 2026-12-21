"""F103 regression: preserve empirical prevalence in the pair-flip objective."""
import math
import unittest

import torch
import torch.nn.functional as F

from train102 import objective


class F103Objective(unittest.TestCase):
    def test_pair_loss_uses_observed_positive_negative_prevalence(self):
        logits = torch.tensor([0.3, -0.1, 0.7, -0.5, 0.2], requires_grad=True)
        parent = torch.tensor([[-2.0, 1.0, 0.0]] * 5)
        target = torch.tensor([2, 1, 0, 2, 0])
        clause_logits = torch.zeros(5, requires_grad=True)
        clause_teacher = torch.tensor([[3.0, 0.0, 0.0]] * 5)

        positive = torch.tensor([True, False, False, True, False])
        negative = ~positive
        for mode, weight in (("control", 1.0), ("neutral", 2.0)):
            actual = objective(logits, target, parent, clause_logits, clause_teacher, mode)
            expected = (
                F.softplus(-logits[positive]).sum()
                + weight * F.softplus(logits[negative]).sum()
            ) / len(target)
            self.assertAlmostEqual(float(actual), float(expected), places=6)

    def test_pair_loss_gradient_scales_with_observed_prevalence(self):
        logits = torch.zeros(5, requires_grad=True)
        parent = torch.tensor([[-2.0, 1.0, 0.0]] * 5)
        target = torch.tensor([2, 1, 0, 2, 0])
        clause_logits = torch.zeros(5, requires_grad=True)
        clause_teacher = torch.tensor([[3.0, 0.0, 0.0]] * 5)

        objective(logits, target, parent, clause_logits, clause_teacher, "neutral").backward()
        expected = torch.tensor([-0.1, 0.2, 0.2, -0.1, 0.2])
        self.assertTrue(torch.allclose(logits.grad, expected, atol=1e-6, rtol=0))


if __name__ == "__main__":
    unittest.main()
