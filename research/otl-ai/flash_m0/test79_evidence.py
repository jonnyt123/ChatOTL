import unittest
from audit79_anchor import reconcile


class HistoricalEvidence(unittest.TestCase):
    def setUp(self):
        common = dict(inputs='i', initial='w', rng_before='r', rng_after='s',
                      loss='l', gradients={'w': 'g'})
        scope = dict(trace='t', profile='portable')
        self.old = dict(**scope, cases={'k': dict(**common, hypothetical_adamw=['a'])})
        case = dict(**common, candidates={'expression_fp64': ['a'], 'expression_fp32': ['b']})
        self.data = dict(**scope, cases={'k': case}, reference_matches={'k': True})

    def test_precision(self):
        self.assertEqual(reconcile(self.data, self.old), 1)
        self.data['profile'] = self.old['profile'] = 'controlled'
        with self.assertRaisesRegex(ValueError, 'flags'):
            reconcile(self.data, self.old)

    def test_forged_match(self):
        for field in ('loss', 'gradients', 'initial', 'inputs', 'rng_before', 'rng_after'):
            with self.subTest(field=field):
                case = self.data['cases']['k']
                original = case[field]
                case[field] = 'changed'
                with self.assertRaisesRegex(ValueError, 'flags'):
                    reconcile(self.data, self.old)
                case[field] = original

    def test_missing_reference(self):
        self.old['cases'].clear()
        with self.assertRaisesRegex(ValueError, 'flags'):
            reconcile(self.data, self.old)

    def test_trace(self):
        self.old['trace'] = 'other'
        with self.assertRaisesRegex(ValueError, 'scope'):
            reconcile(self.data, self.old)
