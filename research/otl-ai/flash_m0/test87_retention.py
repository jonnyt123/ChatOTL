import unittest
from retention87 import check


class Retention(unittest.TestCase):
    def test_no_tradeoff(self):
        def score(missed):
            return dict(correct=10,complete_triplets=2,
                        binary=dict(false_entailment=1,missed_entailment=missed))
        results = {k:{s:dict(metrics=dict(parent=score(2),mild=score(2),guarded=score(1)))
                      for s in 'ab'} for k in ('test','validation','test_high','validation_high',
                        'test_hard','validation_hard','matched','action','action_clauses',
                        'challenge','challenge_clauses')}
        self.assertTrue(check(results)['a_guarded']['retained'])
        self.assertFalse(check(results)['b_mild']['retained'])
        results['matched']['a']['metrics']['guarded']['complete_triplets']=1
        results['test_high']['a']['metrics']['guarded']['binary']['false_entailment']=2
        self.assertEqual(set(check(results)['a_guarded']['failed_checks']),
                         {'complete_groups','test_false_entailment'})
