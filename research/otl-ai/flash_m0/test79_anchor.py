import unittest
from compare79_anchor import qualifies,hex64
class AnchorGate(unittest.TestCase):
    def fixture(self):
        a=dict(vendor='GenuineIntel',profiles={'portable':{'cases':{'a':{'loss':'same'}}}})
        b=dict(vendor='AuthenticAMD',profiles={'portable':{'cases':{'a':{'loss':'same'}}}})
        c=dict(gradient_mismatches=0,modes={'expression_fp64':{'case_mismatches':0}},reference_matches=[16,16])
        return a,b,c
    def test_cross_vendor_exact(self):
        self.assertTrue(qualifies(*self.fixture()))
    def test_same_vendor_rejected(self):
        a,b,c=self.fixture(); b['vendor']='GenuineIntel'
        self.assertFalse(qualifies(a,b,c))
    def test_stage_drift_rejected(self):
        a,b,c=self.fixture(); c['modes']['expression_fp64']['case_mismatches']=1
        self.assertFalse(qualifies(a,b,c))
    def test_reference_drift_rejected(self):
        a,b,c=self.fixture(); c['reference_matches']=[16,15]
        self.assertFalse(qualifies(a,b,c))
    def test_loss_drift_rejected(self):
        a,b,c=self.fixture(); b['profiles']['portable']['cases']['a']['loss']='changed'
        self.assertFalse(qualifies(a,b,c))
    def test_digest_validation(self):
        self.assertTrue(hex64('a'*64)); self.assertFalse(hex64('z'*64))
