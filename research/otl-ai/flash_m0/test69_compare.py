import unittest
from compare69 import changes


class PairedComparison(unittest.TestCase):
    def test_transition_counts(self):
        a=[[1,0,0],[2,0,1],[3,0,1],[4,0,0]]
        b=[[1,0,1],[2,0,0],[3,0,1],[4,0,0]]
        self.assertEqual(changes(a,b)['0'],dict(count=4,gained=1,lost=1,retained_correct=1,both_wrong=1))

    def test_duplicate(self):
        a=[[1,0,0]]*2
        self.assertRaises(ValueError,changes,a,a)

    def test_mismatched_source(self):
        self.assertRaises(ValueError,changes,[[1,0,1]],[[2,0,1]])
