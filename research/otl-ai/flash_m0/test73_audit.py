import unittest
import torch
import language73 as l
import verify73 as v

class IndependentAudit(unittest.TestCase):
    def test_fresh_triplets(self):
        scores=v.triplet_scores([[0,0,0],[1,1,1],[2,2,2],[3,0,1],[4,1,1],[5,2,2]])
        self.assertEqual(scores['complete'],1)
        self.assertEqual(scores['both_neutral_and_contradiction'],2)
    def test_frozen_arms_differ_from_new_arms(self):
        self.assertFalse(set(l.ARMS)&set(v.previous_model.ARMS))
        self.assertEqual(len(l.ARMS),4)
    def test_binary_historical(self):
        x=v.binary_counts(torch.tensor([[2.,1.,1.],[1.,.8,.8],[0.,3.,1.]]),torch.tensor([0,1,2]))
        self.assertEqual(x['historical'],[[1,0],[1,1]])
        self.assertEqual(x['mass_diagnostic'],[[1,0],[0,2]])
