import unittest
import torch
import verify72 as v

class IndependentEvidenceAudit(unittest.TestCase):
    def test_binary_metric_remains_historical(self):
        logits=torch.tensor([[2.,1.,1.],[1.,.8,.8],[0.,3.,1.],[0.,1.,3.]])
        result=v.binary_counts(logits,torch.tensor([0,1,1,2]))
        self.assertEqual(result['historical'],[[1,0],[1,2]])
        self.assertEqual(result['mass_diagnostic'],[[1,0],[0,3]])
        self.assertEqual(result['disagreements'],1)
    def test_reject_invalid(self):
        for logits,y in [(torch.tensor([[float('nan'),0.,1.]]),torch.tensor([0])),
                         (torch.zeros(1,3),torch.tensor([3])),
                         (torch.zeros(1,2),torch.tensor([0]))]:
            with self.assertRaises(ValueError):
                v.binary_counts(logits,y)
