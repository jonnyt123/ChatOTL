"""F103 regression: preserve empirical prevalence in the pair-flip objective."""
import unittest

import torch
import torch.nn.functional as F

from train103 import objective, init


from plan103 import LR, negative_weight, threshold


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

    def test_weighted_loss_uses_zero_decision_threshold(self):
        self.assertEqual(threshold("control"), 0.0)
        self.assertEqual(threshold("neutral"), 0.0)
        self.assertEqual(negative_weight("control"), 1.0)
        self.assertEqual(negative_weight("neutral"), 2.0)

    def test_initialization_and_optimizer_match_f103_contract(self):
        for mode in ("control", "neutral"):
            head, optimizer = init("a", mode)
            self.assertAlmostEqual(float(head.pair[-1].bias), -1.0, places=6)
            self.assertEqual(optimizer.param_groups[0]["lr"], LR)
            self.assertEqual(LR, 0.0012)

    def test_no_eligible_pairs_is_finite_zero(self):
        logits = torch.zeros(3, requires_grad=True)
        parent = torch.tensor([[3.0, 0.0, 0.0]] * 3)
        target = torch.tensor([0, 1, 2])
        clause = torch.zeros(3, requires_grad=True)
        clause_teacher = parent.clone()
        loss = objective(logits, target, parent, clause, clause_teacher, "neutral")
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(float(loss), 0.0)

    def test_long_workflow_run_blocks_do_not_embed_expressions(self):
        from pathlib import Path

        workflow = Path(__file__).resolve().parents[3] / ".github" / "workflows" / "flash103-train.yml"
        lines = workflow.read_text().splitlines()
        for index, line in enumerate(lines):
            if line.strip() != "run: |":
                continue
            indent = len(line) - len(line.lstrip())
            end = index + 1
            while end < len(lines):
                candidate = lines[end]
                if candidate.strip() and len(candidate) - len(candidate.lstrip()) <= indent:
                    break
                end += 1
            block = "\n".join(lines[index + 1:end])
            if len(block) > 21000:
                self.assertNotIn("${{", block, "GitHub caps expression-bearing run blocks at 21,000 characters")

    def test_workflow_keeps_f101_and_f103_reservations_distinct(self):
        from pathlib import Path

        workflow = Path(__file__).resolve().parents[3] / ".github" / "workflows" / "flash103-train.yml"
        source = workflow.read_text()
        self.assertIn("f101lock=a042dbc43462884592525c866f350ce15aa932d0", source)
        self.assertIn('refs/heads/research/flash101-reserved | cut -f1)" = "$f101lock"', source)
        self.assertIn('f103lock="$F103_RESERVATION"', source)
        self.assertIn('refs/heads/research/flash103-reserved-$GITHUB_RUN_ID | cut -f1)" = "$f103lock"', source)

    def test_selector_uses_f102_and_f103_validation_but_no_test_panels(self):
        from select103 import choose, KEYS
        self.assertIn("f102_validation", KEYS)
        self.assertIn("f103_validation", KEYS)
        panel = {
            "labels": "012",
            "high": "111",
            "seeds": {
                seed: {"scores": {mode: {"pred": "012"} for mode in ("parent", "control", "neutral")}}
                for seed in ("a", "b")
            },
        }
        records = {key: panel for key in KEYS}
        self.assertEqual(choose(records)["selected"], "parent")
        with self.assertRaises(ValueError):
            choose(dict(records, f103_test=panel))


if __name__ == "__main__":
    unittest.main()
