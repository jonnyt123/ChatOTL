from unittest import TestCase
from consensus89 import features,vote,fit


class Consensus(TestCase):
    def test_disagreement_only(self):
        parent = [(0.,.125,0.)]*3
        other = [(0.,.125,0.),(.05,0.,0.),(1.,0.,0.)]
        d = features(([1,1,0],[1,0,1],{'a':dict(parent=parent,mild=other,guarded=parent)}),'a')
        self.assertEqual(vote(d,d[2][1],30,-30).tolist(),[1,1,0])
        self.assertEqual(vote(d,d[2][1],0,0).tolist(),[1,1,1])

    def test_holdout(self):
        with self.assertRaises(ValueError):
            fit(dict(validation=None,fresh_test=None))
