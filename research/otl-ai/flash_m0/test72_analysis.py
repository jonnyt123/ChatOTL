import unittest
from analyze72 import binary_check, pair_check, matrix, collapse

class Reconciliation(unittest.TestCase):
    def test_collapse(self):
        self.assertEqual(collapse([[1,2,3],[4,5,6],[7,8,9]]),[[1,5],[11,28]])
    def test_binary_direction(self):
        p=dict(confusion=[[2,1,1],[1,1,0],[1,0,1]],count=8)
        h=collapse(p['confusion'])
        d=dict(historical=h,mass_diagnostic=[[1,3],[1,3]],disagreements=2,count=8)
        self.assertEqual(binary_check(d,p)['disagreements'],2)
        for change in (dict(disagreements=1),dict(historical=[[1,3],[2,2]]),dict(mass_diagnostic=[[3,1],[1,3]])):
            with self.assertRaises(ValueError): binary_check(dict(d,**change),p)
    def test_counts(self):
        for m in ([[True,0],[0,1]],[[1,-1],[0,1]],[[1,0,0],[0,1,0]]):
            with self.assertRaises(ValueError): matrix(m,2)
    def test_pair_accounting(self):
        a={'x':dict(confusion=[[2,1],[1,2]])}
        b={'x':dict(confusion=[[3,0],[2,1]])}
        q={'x':{'0':dict(count=3,gained=1,lost=0,retained_correct=2,both_wrong=0),
                '1':dict(count=3,gained=0,lost=1,retained_correct=1,both_wrong=1)}}
        pair_check(a,b,q)
        q['x']['1']['both_wrong']=0
        with self.assertRaises(ValueError): pair_check(a,b,q)
        with self.assertRaises(ValueError): pair_check(a,b,{})
