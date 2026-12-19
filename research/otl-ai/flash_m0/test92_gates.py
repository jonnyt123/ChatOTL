import unittest
from copy import deepcopy
from gates92 import gates
from recount92 import SIZES
from recount91 import count


def records():
    base=dict(correct=10,hard=4,complete=2,false=3,missed=3)
    improved=dict(correct=12,hard=5,complete=3,false=2,missed=2)
    return {k:dict(parent=base.copy(),calibrated=improved.copy(),change={'delta':2})
            for k in SIZES}


class Gates(unittest.TestCase):
    def test_retain_all(self):
        a,b=records(),records()
        del a['f92']
        self.assertEqual(gates(a,b),[])

    def test_old_false(self):
        a,b=records(),records()
        del a['f92']
        a['test']['calibrated']['false']=4
        self.assertIn('test_false',gates(a,b))

    def test_role_regression(self):
        a,b=records(),records()
        del a['f92']
        b['f91']['calibrated']['complete']=1
        self.assertIn('f91_F91_complete',gates(a,b))

    def test_new_false_and_no_gain(self):
        a,b=records(),records()
        del a['f92']
        b['f92']['calibrated']['correct']=10
        b['f92']['calibrated']['false']=4
        self.assertIn('f92_false',gates(a,b))
        self.assertIn('f92_no_gain',gates(a,b))

    def test_count(self):
        m=count([0,1,2],[1,1,1],[0,0,2],True)
        self.assertEqual((m['correct'],m['false'],m['missed'],m['hard'],m['complete']),(2,1,0,1,0))
