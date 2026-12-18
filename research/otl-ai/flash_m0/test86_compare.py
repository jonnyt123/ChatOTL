import unittest
from compare86 import binary,compare,SIZES,MODES


class Errors(unittest.TestCase):
    def test_decomposition(self):
        r = binary([[6,1,1],[2,4,1],[1,2,2]])
        self.assertEqual(r,dict(false_entailment=3,missed_entailment=2,swaps=3,balanced_accuracy=.75))

    def test_empty(self):
        with self.assertRaises(ValueError):
            binary([[3,0,0],[0,0,0],[0,0,0]])

    def test_entailment_collapse(self):
        panels = {}
        for k,n in SIZES.items():
            y = ('012'*n)[:n]
            high = '1'*dict(validation=1018,test=980).get(k,0)
            scores = {m:dict(pred=y,nll=0.,correct=n) for m in MODES}
            scores['balanced'] = dict(pred='0'*n,nll=2.,correct=y.count('0'))
            panels[k] = dict(labels=y,high=high.ljust(n,'0'),
                             seeds={s:dict(max_delta=0.,scores=scores) for s in 'ab'})
        result = compare(panels)
        b = result['test_high']['b']['metrics']['balanced']['binary']
        self.assertEqual(b['balanced_accuracy'],.5)
        self.assertEqual(b['false_entailment'],653)
        self.assertEqual(result['test_hard']['a']['balanced_vs']['control']['lost'],653)
