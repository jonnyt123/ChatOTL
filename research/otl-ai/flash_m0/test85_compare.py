import unittest
from compare85 import triplets,compare,SIZES,MODES


class Panel(unittest.TestCase):
    def test_group(self):
        self.assertEqual(triplets('012012','011012'),1)
        self.assertEqual(triplets('012012','010112'),0)
        with self.assertRaises(ValueError):
            triplets('021','021')

    def test_recount(self):
        records = {}
        for key,n in SIZES.items():
            y = ('012'*n)[:n]
            high = '1'*dict(validation=1018,test=980).get(key,0)
            scores = {m:dict(pred=y,nll=0.,correct=n) for m in MODES}
            records[key] = dict(labels=y,high=high.ljust(n,'0'),
                                seeds={s:dict(max_delta=0.,scores=scores) for s in 'ab'})
        result = compare(records)
        self.assertEqual(result['matched']['a']['metrics']['control']['complete_triplets'],300)
        self.assertEqual(result['test_hard']['b']['metrics']['contrast']['n'],653)
        records['test']['seeds']['a']['scores']['contrast']['correct'] -= 1
        with self.assertRaisesRegex(ValueError,'count'):
            compare(records)
