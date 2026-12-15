import unittest
import torch
import language75 as l
import verify75 as v

class AlignmentAudit(unittest.TestCase):
    def test_historical_architecture_reconstruction(self):
        for arm in l.previous.ARMS:
            m,_=l.previous.init(arm)
            self.assertEqual(isinstance(m.local,l.previous.MixedContextConv),'_wide_' in arm)
            self.assertEqual(sum(w.numel() for w in m.parameters()),329977)

    def test_null_fallback_for_absent_keys(self):
        h=torch.randn(2,3,4)
        ids=torch.tensor([[1,2,3],[0,0,0]])
        a,b=l.partners(h,h.softmax(-1),ids,torch.full((2,3),-1))
        self.assertEqual(a.abs().sum().item(),0.)
        self.assertEqual(b.abs().sum().item(),0.)

    def test_binary_historical(self):
        s=v.binary_counts(torch.tensor([[2.,1.,1.],[1.,.8,.8],[0.,3.,1.]]),torch.tensor([0,1,2]))
        self.assertEqual(s['historical'],[[1,0],[1,1]])
        self.assertEqual(s['mass_diagnostic'],[[1,0],[0,2]])
