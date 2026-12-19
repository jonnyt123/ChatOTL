from unittest import TestCase
from shared89 import features,decision,qualify,search


class Shared(TestCase):
    def test_confidence_boundary(self):
        old = [(.25,0.,0.),(.125,0.,0.),(2.,0.,0.),(.125,0.,0.)]
        new = [(0.,1.,0.)]*3+[(.125,0.,0.)]
        d = features(([0]*4,[1,1,0,1],{'a':dict(parent=old,mild=new,guarded=new)}),'a')
        self.assertEqual(decision(d,d[2][1],25,15).tolist(),[0,1,1,1])
        self.assertEqual(decision(d,d[2][1],0,0).tolist(),[0,0,1,0])

    def test_bound(self):
        b = dict(correct=10,hard=5,complete=1,false=1,missed=2)
        for key in b:
            self.assertFalse(qualify(b,{**b,key:b[key]+(1 if key in ('false','missed') else -1)}))

    def test_test_rejected(self):
        with self.assertRaisesRegex(ValueError,'validation only'):
            search(dict(validation=None,fresh_test=None))
