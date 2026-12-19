from unittest import TestCase
from audit89 import gates,replay,KEYS


class Audit(TestCase):
    def test_no_compensation(self):
        base = dict(correct=9,complete=2,hard=2,missed=2,false=1)
        r = {k:dict(parent=base,calibrated=dict(base,missed=1)) for k in KEYS}
        self.assertEqual(gates(r),[])
        r[KEYS[1]]['calibrated'].update(correct=10,complete=1,false=2)
        self.assertEqual(set(gates(r)),{'fresh_test_complete','fresh_test_false'})

    def test_scalar(self):
        x = [(0.,1.,0.),(.25,0.,0.)]
        z = {'a':dict(parent=x,mild=x,guarded=[(1.,0.,0.),(0.,1.,0.)])}
        rule = dict(weights=[0,0,4],limit=25,offset=0)
        self.assertEqual(replay(([0,0],[0,1],z),'a',rule),[0,0])
