from unittest import TestCase
from audit88 import failures,independent,paired


class Replay(TestCase):
    def test_cross_seed(self):
        scores = {s:{m:[(0.,0.,0.),(.125,0.,-1.)] for m in ('parent','mild','guarded')} for s in 'ab'}
        scores['b']['guarded'][1] = (-1.,0.,-1.)
        p = dict(seeds='ab',weights=[0,3,1],offset=10)
        self.assertEqual(independent(([0,1],[0,1],scores),p),[0,1])

    def test_equal_totals(self):
        self.assertEqual(paired([0,1],[0,2],[1,1]),dict(fixed=1,lost=1,delta=0))

    def test_retention(self):
        row = dict(correct=100,missed=10,false=4,hard=16,complete=3)
        reports = {k:dict(parent=row,calibrated=dict(row,missed=9)) for k in ('test','validation','matched')}
        self.assertFalse(failures(reports))
        reports['matched']['calibrated']['complete']=2
        reports['test']['calibrated']['false']=5
        self.assertEqual(set(failures(reports)),{'test_false','complete'})
