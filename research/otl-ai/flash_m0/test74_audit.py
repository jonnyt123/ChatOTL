import unittest
import torch
import language74 as l
import verify74 as v

class IndependentAudit(unittest.TestCase):
    def test_fresh_triplet_accounting(self):
        s=v.triplet_scores([[0,0,0],[1,1,1],[2,2,2],[3,0,1],[4,1,1],[5,2,2]])
        self.assertEqual(s['complete'],1)
        self.assertEqual(s['both_neutral_and_contradiction'],2)
    def test_frozen_model_types(self):
        for a in l.previous.ARMS:
            m,_=l.previous.init(a)
            self.assertNotIsInstance(m.local,l.MixedContextConv)
        self.assertEqual(len(l.ARMS),4)
    def test_binary_historical(self):
        s=v.binary_counts(torch.tensor([[2.,1.,1.],[1.,.8,.8],[0.,3.,1.]]),torch.tensor([0,1,2]))
        self.assertEqual(s['historical'],[[1,0],[1,1]])
        self.assertEqual(s['mass_diagnostic'],[[1,0],[0,2]])
