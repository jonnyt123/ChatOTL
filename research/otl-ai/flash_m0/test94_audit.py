import unittest
from copy import deepcopy
from audit94 import verify_identities,gates94,SIZES


def fixture():
    rows=[]
    for i in range(600):
        for j in range(3):
            rows.append(dict(source='snli',split='train',group='g'+str(i),label=j,index=i*3+j,
                             sentence_sha256=[f'{i}:premise',f'{i}:hypothesis:{j}']))
    return rows


def metrics():
    base=dict(correct=10,hard=4,complete=2,false=3,missed=3)
    now=dict(correct=12,hard=5,complete=3,false=2,missed=2)
    return {k:dict(parent=base.copy(),calibrated=now.copy(),change={'delta':2}) for k in SIZES}


class Audit(unittest.TestCase):
    def test_identity_inventory(self):
        x=fixture()
        y='012'*600
        self.assertEqual(verify_identities(x,y),dict(rows=1800,images=600,sentences=2400))
        x[4]['sentence_sha256'][1]=x[1]['sentence_sha256'][1]
        with self.assertRaisesRegex(ValueError,'sentence identity'):verify_identities(x,y)

    def test_gates(self):
        rec={k:metrics() for k in ('historical','f91','f92','f93')}
        for k in ('f92','f94'):del rec['historical'][k]
        for k in ('f91','f92'):del rec[k]['f94']
        self.assertEqual(gates94(rec),[])
        rec['f93']['f91']['calibrated']['correct']=9
        rec['f93']['f94']['calibrated']['missed']=4
        self.assertIn('f91_f93_correct',gates94(rec))
        self.assertIn('f94_missed',gates94(rec))
