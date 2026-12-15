import copy
import unittest
from analyze74 import check_control,replicated

class ArchitectureClosure(unittest.TestCase):
    def fixture(self):
        return dict(panels={'a':dict(prediction_sha256='a'*64,confusion=[[1,0],[0,1]])},
                    triplets={'complete':1},fresh_triplets={'complete':1},
                    structural={'groups':{'all':{'preferred':2}}})
    def test_control_exact(self):
        a=self.fixture()
        check_control(a,copy.deepcopy(a))
    def test_hash_drift(self):
        a=self.fixture()
        b=copy.deepcopy(a)
        b['panels']['a']['prediction_sha256']='b'*64
        with self.assertRaises(ValueError): check_control(a,b)
    def test_structural_drift(self):
        a=self.fixture()
        b=copy.deepcopy(a)
        b['structural']['groups']['all']['preferred']=1
        with self.assertRaises(ValueError): check_control(a,b)
    def test_replication_is_seed_specific(self):
        def m(x):
            return dict(scores={'a':x},nli_correct=x,fresh_triplets={'complete':x},triplets={'complete':x},hans_nonentailment=x,role={'both_binary_correct':x})
        z=replicated(dict(context_control_a=m(10),context_control_b=m(10),context_wide_a=m(15),context_wide_b=m(9)))
        self.assertEqual(z['a']['mean'],2)
        self.assertFalse(z['a']['improves_both'])
        self.assertFalse(z['a']['nonregresses_both'])
