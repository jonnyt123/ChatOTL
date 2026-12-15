import unittest
from analyze71 import independent_totals


class Comparisons(unittest.TestCase):
    def test_offsetting_errors(self):
        q=dict(gains=4,losses=3,net=1,labels={'0':dict(gained=1,lost=2),'1':dict(gained=3,lost=1)})
        independent_totals({'test':4},{'test':5},{'test':q})
        q.update(gains=5,losses=4)
        self.assertRaises(ValueError,independent_totals,{'test':4},{'test':5},{'test':q})

    def test_missing_panel(self):
        self.assertRaises(ValueError,independent_totals,{'test':4},{'test':5},{})
